"""
Our changes to VIGS-Fusion (github.com/AbdoullahNdoye/VIGS-Fusion), applied when the vigs image is built.
    python3 patch_vigs.py <VIGS-Fusion source folder>
Every change fails loudly if the upstream text moved, so a new upstream version can't be half-patched.

1. Memory budget for the car (Jetson, 8 GB shared by CPU + GPU; VIGS gets 2.0-2.2 GB):
   - max_gaussians (was fixed at 1,000,000) and tile_reserve (tile entries reserved per Gaussian, was 80;
     the two sorting buffers are 12 bytes x tile_reserve per Gaussian, the biggest cost). All GPU memory is
     reserved at start, so the budget is fixed before the first frame.
   - guards: upstream writes new Gaussians and tile entries without checking the buffer size (overflow ->
     corrupted GPU memory); now extra ones are dropped and counted.
   - max_keyframes: each keyframe keeps color, depth and normals on the GPU; a sliding window of this many
     (the oldest goes, its Gaussians stay).
2. Input: depth 16UC1 in millimeters (our camera) is converted to 32FC1 meters (what VIGS uses).
3. Headless: the OpenCV debug windows only open with viewer:=true (the car has no screen).
4. Saving the splat (upstream: only by pressing 's' in a window):
   - save_dir/latest.ply every save_every_s; save_dir/lap_N.ply on each /laps/event (lap recorder);
     on topic /vigs/save (std_msgs/Empty); and at shutdown.
   - /vigs/status (JSON): Gaussians used / max, keyframes, dropped entries, frames processed.
5. Undistortion (VIGS ignores lens distortion; the OAK-D Pro W's wide lens would bow straight lines).
6. QoS: subscribe best effort, as our camera publishes (upstream: reliable -> never connects).
7. Peak tile entries on /vigs/status, to size tile_reserve from measurements.
8. Track-area trimming: Gaussians far from where the car drove, below the floor / above 2.3 m, or huge, removed.
9. People (moving: ghosts) and obstacle edges (stereo "flying pixels": floaters) masked out of the depth with
   the camera model's /oak/nn/classes.
10. CUDA 13 / headless build fixes, PLY export size.
11. Clean exit: the final save in main(), then _Exit (upstream's teardown triple-freed Ceres costs: SIGBUS, -7).
12. No zero-grid kernel launches when a keyframe sees none of the map (the mid-run crash on the real camera).
13. The same guard on every other launch sized by the Gaussian count.
14. Camera pose from the car's EKF (pose_source): VIGS's own tracking drifted even while the car stood still, so
    its maps came out as long straight strips. "ekf": every frame at the EKF pose (TF odom -> camera); VIGS still
    builds the map live (keyframes, new Gaussians from depth, pruning, densifying, the mapping optimization).
    "ekf_refine": the EKF leads, VIGS confirms: its image alignment (by default only when a new keyframe is
    added, refine_keyframes_only, which skips VIGS's costly per-frame alignment) may correct the EKF pose by at most
    refine_per_m / refine_deg_per_m per meter driven since the last alignment: enough to take out the EKF's drift
    around a lap, nothing while the car stands. Alignments that hit the limit are counted (/vigs/status).
"""
import pathlib
import sys

root = pathlib.Path(sys.argv[1])


def patch(rel, old, new, count=1):
    p = root / rel
    s = p.read_text()
    n = s.count(old)
    if n != count:
        sys.exit(f"patch_vigs: {rel}: expected {count} x {old[:60]!r}, found {n}")
    p.write_text(s.replace(old, new))


# ---------------------------------------------------------------- 1. memory budget + guards
# capacity limits live in the kernels' compilation unit, set from the host
patch("src/GaussianSplattingSlamKernels.cu", "namespace gaussian_splatting_slam\n{", """namespace gaussian_splatting_slam
{
    __device__ uint32_t g_maxGaussians = 1000000u;
    __device__ uint32_t g_maxInstances = 80000000u;
    void setCapacityLimits(uint32_t maxGaussians, uint32_t maxInstances)
    {
        cudaMemcpyToSymbol(g_maxGaussians, &maxGaussians, sizeof(uint32_t));
        cudaMemcpyToSymbol(g_maxInstances, &maxInstances, sizeof(uint32_t));
    }
""")
patch("src/GaussianSplattingSlamKernels.cu", """                uint32_t instance = atomicAggInc(instanceCounterPtr);
                indices[instance] = idx;""", """                uint32_t instance = atomicAggInc(instanceCounterPtr);
                if (instance >= g_maxInstances)
                    continue; // buffer full: this tile entry is dropped (counted on the host)
                indices[instance] = idx;""")
for ind, n in (("        ", 1), ("            ", 2)):    # all 3 places that create Gaussians (init + 2 densify paths)
    patch("src/GaussianSplattingSlamKernels.cu", f"\n\n{ind}uint32_t idx = atomicAggInc(instanceCounter);\n",
          f"\n\n{ind}uint32_t idx = atomicAggInc(instanceCounter);\n{ind}if (idx >= g_maxGaussians)\n"
          f"{ind}    return; // at max_gaussians: no new Gaussian (the map keeps refining the existing ones)\n", count=n)
patch("include/gaussian_splatting_slam/GaussianSplattingSlam.hpp", "namespace gaussian_splatting_slam\n{", """namespace gaussian_splatting_slam
{
    void setCapacityLimits(uint32_t maxGaussians, uint32_t maxInstances);
""")
# constructor: buffers sized from the budget (set by configureBudget before the first frame)
patch("src/GaussianSplattingSlam.cu", """    GaussianSplattingSlam::~GaussianSplattingSlam()
    {""", """    void GaussianSplattingSlam::configureBudget(uint32_t maxGaussians, uint32_t tileReserve, uint32_t maxKeyframes)
    {
        nbGaussiansMax = maxGaussians;
        maxKeyframes_ = maxKeyframes;
        maxInstances_ = maxGaussians * tileReserve;
        gaussians.resize(nbGaussiansMax);
        deltaGaussians.resize(nbGaussiansMax);
        indices.resize(maxInstances_);
        hashes.resize(maxInstances_);
        states.resize(nbGaussiansMax);
        keyframeVis.resize(nbGaussiansMax);
        frameVis.resize(nbGaussiansMax);
        posGradVar.resize(nbGaussiansMax);
        deltaGaussian3Ds.resize(nbGaussiansMax);
        adamStates.resize(nbGaussiansMax);
        cudaMemset(thrust::raw_pointer_cast(adamStates.data()), 0, sizeof(AdamStateGaussian3D) * nbGaussiansMax);
        outlierProb.resize(nbGaussiansMax);
        totalAlpha.resize(nbGaussiansMax);
        setCapacityLimits(nbGaussiansMax, maxInstances_);
    }

    GaussianSplattingSlam::~GaussianSplattingSlam()
    {""")
patch("src/GaussianSplattingSlam.cu", "indices.resize(nbGaussiansMax * 80);", "indices.resize(1);")
patch("src/GaussianSplattingSlam.cu", "hashes.resize(nbGaussiansMax * 80);", "hashes.resize(1);")
patch("include/gaussian_splatting_slam/GaussianSplattingSlam.hpp", "        void addKeyframe();", """        void addKeyframe();

    public:
        // robocar26: memory budget, set once before the first frame
        // defined in GaussianSplattingSlam.cu: device_vector resize can't compile in the plain C++ files that
        // include this header (g++: "unimplemented for this system")
        void configureBudget(uint32_t maxGaussians, uint32_t tileReserve, uint32_t maxKeyframes);
        uint32_t nbGaussiansUsed() const { return nbGaussians; }
        uint32_t nbGaussiansCap() const { return nbGaussiansMax; }
        size_t nbKeyframes() const { return keyframes.size(); }
        uint64_t droppedInstances() const { return droppedInstances_; }
        void exportPLYLocked(const std::string &filename)
        {
            optimizationMutex.lock();
            exportPLY(filename);
            optimizationMutex.unlock();
        }
        bool showWindows = false;

    protected:
        uint32_t maxKeyframes_ = 1000000u;
        uint32_t maxInstances_ = 80000000u;
        uint64_t droppedInstances_ = 0;

    public:""")
# after densify / hashing the counters can be past the buffers: clamp (and count what was dropped)
patch("src/GaussianSplattingSlam.cu", """        nbGaussians = *instanceCounterPtr.data_host();""",
      """        nbGaussians = std::min(*instanceCounterPtr.data_host(), nbGaussiansMax);""", count=3)
patch("src/GaussianSplattingSlam.cu", """        instanceCounterPtr.download();
        uint32_t nbInstances = *instanceCounterPtr.data_host();""", """        instanceCounterPtr.download();
        uint32_t nbInstances = *instanceCounterPtr.data_host();
        if (nbInstances > maxInstances_)
        {
            droppedInstances_ += nbInstances - maxInstances_;
            nbInstances = maxInstances_;
        }""")
patch("src/GaussianSplattingSlam.cu", """    void GaussianSplattingSlam::addKeyframe()
    {""", """    void GaussianSplattingSlam::addKeyframe()
    {
        // robocar26: a sliding window of max_keyframes (each holds color, depth, normals on the GPU): at the budget
        // the oldest keyframe goes, its Gaussians stay in the map. Was "no keyframe past the budget", which in EKF mode
        // left prune() running on every frame with nothing added: the 2026-12-09 replay peaked at 41k Gaussians a
        // third of the way in and ended at 6k, the splat a patch near the start. compute() holds optimizationMutex.
        while (keyframes.size() >= maxKeyframes_ && !keyframes.empty())
            keyframes.erase(keyframes.begin());""")

# ---------------------------------------------------------------- 3. headless
patch("src/GaussianSplattingSlam.cu", """        while (!stopDisplay)
        {
            display();""", """        while (!stopDisplay)
        {
            if (showWindows)
                display();""")

# ---------------------------------------------------------------- 2. depth in mm -> m, 4. saving, status
node = "src/GaussianSplattingSlamNode.cpp"
patch(node, """                depthImg = cv_bridge::toCvShare(msg_depth)->image;""", """                depthImg = cv_bridge::toCvShare(msg_depth)->image;
                if (depthImg.type() == CV_16UC1) // robocar26: OAK depth in mm -> meters (float) as VIGS expects
                {
                    cv::Mat m;
                    depthImg.convertTo(m, CV_32FC1, 0.001);
                    depthImg = m;
                }""")
patch(node, """        this->declare_parameter("viewer", true);""", """        this->declare_parameter("viewer", true);
        // robocar26: memory budget + saving
        this->declare_parameter<int>("max_gaussians", 1500000);
        this->declare_parameter<int>("tile_reserve", 20);
        this->declare_parameter<int>("max_keyframes", 150);
        this->declare_parameter<std::string>("save_dir", "/data/splats/vigs");
        this->declare_parameter<double>("save_every_s", 120.0);
        gss.configureBudget((uint32_t)this->get_parameter("max_gaussians").as_int(),
                            (uint32_t)this->get_parameter("tile_reserve").as_int(),
                            (uint32_t)this->get_parameter("max_keyframes").as_int());
        saveDir_ = this->get_parameter("save_dir").as_string();
        std::filesystem::create_directories(saveDir_);
        statusPub_ = this->create_publisher<std_msgs::msg::String>("vigs/status", 10);
        saveSub_ = this->create_subscription<std_msgs::msg::Empty>("vigs/save", 10,
            [this](std_msgs::msg::Empty::ConstSharedPtr) { saveSplat("latest.ply"); });
        lapSub_ = this->create_subscription<std_msgs::msg::String>("laps/event", 10,
            [this](std_msgs::msg::String::ConstSharedPtr) { saveSplat("lap_" + std::to_string(++laps_) + ".ply"); });
        saveTimer_ = this->create_wall_timer(
            std::chrono::milliseconds((int)(1000 * this->get_parameter("save_every_s").as_double())),
            [this]() { saveSplat("latest.ply"); });
        statusTimer_ = this->create_wall_timer(std::chrono::seconds(1), [this]() {
            std_msgs::msg::String s;
            s.data = "{\\"gaussians\\": " + std::to_string(gss.nbGaussiansUsed()) + ", \\"max_gaussians\\": " +
                     std::to_string(gss.nbGaussiansCap()) + ", \\"keyframes\\": " + std::to_string(gss.nbKeyframes()) +
                     ", \\"dropped_tile_entries\\": " + std::to_string(gss.droppedInstances()) +
                     ", \\"frames\\": " + std::to_string(framesDone_) + ", \\"laps_saved\\": " + std::to_string(laps_) + "}";
            statusPub_->publish(s);
        });""")
patch(node, """            sync_rgbd_imu();
        }
    }""", """            sync_rgbd_imu();
            framesDone_++;
        }
    }

    void GaussianSplattingSlamNode::saveSplat(const std::string &name)
    {
        if (!gss.isInitialized() || gss.nbGaussiansUsed() == 0)
            return;
        const std::string tmp = saveDir_ + "/." + name + ".tmp", out = saveDir_ + "/" + name;
        gss.exportPLYLocked(tmp);
        std::filesystem::rename(tmp, out); // complete files only
        RCLCPP_INFO(this->get_logger(), "saved %s (%u Gaussians)", out.c_str(), gss.nbGaussiansUsed());
    }""")
hpp = "include/gaussian_splatting_slam/GaussianSplattingSlamNode.hpp"
patch(hpp, "#include <rclcpp/rclcpp.hpp>", """#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/empty.hpp>
#include <std_msgs/msg/string.hpp>
#include <filesystem>""")
patch(hpp, "        typedef message_filters::sync_policies::ApproximateTime", """    public:
        void saveSplat(const std::string &name);

    protected:
        std::string saveDir_;
        int laps_ = 0;
        uint64_t framesDone_ = 0;
        rclcpp::Publisher<std_msgs::msg::String>::SharedPtr statusPub_;
        rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr saveSub_;
        rclcpp::Subscription<std_msgs::msg::String>::SharedPtr lapSub_;
        rclcpp::TimerBase::SharedPtr saveTimer_, statusTimer_;

        typedef message_filters::sync_policies::ApproximateTime""")
patch(node, """    GaussianSplattingSlamNode::~GaussianSplattingSlamNode()
    {
    }""", """    GaussianSplattingSlamNode::~GaussianSplattingSlamNode()
    {
        saveSplat("latest.ply"); // robocar26: keep the map when stopped
    }""")
# 2. constructor: tiny buffers until configureBudget (thrust doesn't give memory back when shrinking)
patch("src/GaussianSplattingSlam.cu", "nbGaussiansMax(1000000)", "nbGaussiansMax(1)")
# 3. build: std_msgs
patch("CMakeLists.txt", "find_package(nav_msgs REQUIRED)", "find_package(nav_msgs REQUIRED)\nfind_package(std_msgs REQUIRED)")
patch("CMakeLists.txt", """ament_target_dependencies( GaussianSplattingSlamNode
  rclcpp""", """ament_target_dependencies( GaussianSplattingSlamNode
  rclcpp
  std_msgs""")
patch("package.xml", "  <build_depend>nav_msgs</build_depend>", "  <build_depend>nav_msgs</build_depend>\n  <depend>std_msgs</depend>")
# ---------------------------------------------------------------- 6. QoS: our camera publishes best effort
# (sensor data); upstream subscribes reliable, which never connects to a best-effort publisher (no data, no error).
patch(node, """        rmw_qos_profile_t qos_profile = rmw_qos_profile_default;
        qos_profile.depth = 1;""", """        rmw_qos_profile_t qos_profile = rmw_qos_profile_sensor_data;
        qos_profile.depth = 2;""")
patch(node, """          imuSub(this, "imu"),""", """          imuSub(this, "imu", rmw_qos_profile_sensor_data),""")
patch(node, """create_subscription<sensor_msgs::msg::Imu>("imu_preint", 100,""",
      """create_subscription<sensor_msgs::msg::Imu>("imu_preint", rclcpp::SensorDataQoS().keep_last(200),""")
patch(node, """create_subscription<sensor_msgs::msg::CameraInfo>("camera_info", 1,""",
      """create_subscription<sensor_msgs::msg::CameraInfo>("camera_info", rclcpp::SensorDataQoS().keep_last(1),""")

# ---------------------------------------------------------------- 5. undistort (wide-angle OAK lens)
# Upstream uses only fx, fy, cx, cy and ignores lens distortion: with the OAK-D Pro W's wide lens straight tape
# lines would come out bowed. Undistort color (linear) and depth (nearest, no blending across edges) once per
# frame with maps built from the first camera_info, and give VIGS the undistorted camera's intrinsics.
patch(node, """        CameraParameters params;
        params.f.x = info->k[0];
        params.c.x = info->k[2];//- roi.x;
        params.f.y = info->k[4];
        params.c.y = info->k[5];// - roi.y;""", """        CameraParameters params;
        params.f.x = info->k[0];
        params.c.x = info->k[2];//- roi.x;
        params.f.y = info->k[4];
        params.c.y = info->k[5];// - roi.y;
        bool distorted = false;
        for (double d : info->d)
            distorted |= std::abs(d) > 1e-9;
        if (distorted)
        {
            if (undistMapX_.empty())
            {
                cv::Mat K = (cv::Mat_<double>(3, 3) << info->k[0], 0, info->k[2], 0, info->k[4], info->k[5], 0, 0, 1);
                cv::Mat D(1, (int)info->d.size(), CV_64F);
                for (size_t i = 0; i < info->d.size(); i++)
                    D.at<double>(0, (int)i) = info->d[i];
                cv::Size sz(info->width, info->height);
                undistK_ = cv::getOptimalNewCameraMatrix(K, D, sz, 0.0, sz); // only valid pixels
                cv::initUndistortRectifyMap(K, D, cv::Mat(), undistK_, sz, CV_32FC1, undistMapX_, undistMapY_);
                RCLCPP_INFO(this->get_logger(), "undistorting the camera (%s, %zu coefficients)",
                            info->distortion_model.c_str(), info->d.size());
            }
            params.f.x = undistK_.at<double>(0, 0);
            params.c.x = undistK_.at<double>(0, 2);
            params.f.y = undistK_.at<double>(1, 1);
            params.c.y = undistK_.at<double>(1, 2);
        }""")
patch(node, """            localDepthImg = depthImg.clone();
            localRgbImg = rgbImg.clone();""", """            if (!undistMapX_.empty())
            {
                cv::remap(depthImg, localDepthImg, undistMapX_, undistMapY_, cv::INTER_NEAREST);
                cv::remap(rgbImg, localRgbImg, undistMapX_, undistMapY_, cv::INTER_LINEAR);
            }
            else
            {
                localDepthImg = depthImg.clone();
                localRgbImg = rgbImg.clone();
            }""")
patch(hpp, """        std::string saveDir_;""", """        std::string saveDir_;
        cv::Mat undistMapX_, undistMapY_, undistK_;""")

# ---------------------------------------------------------------- 7. tile entries actually used
# The tile-sort buffers (indices + hashes, 12 B per entry) are one pool of max_gaussians x tile_reserve
# entries; only Gaussians on screen use any. /vigs/status reports the peak so tile_reserve can be set from
# measurements, not guessed (the overflow guard drops + counts entries if it is ever too small).
cu = "src/GaussianSplattingSlam.cu"
gh = "include/gaussian_splatting_slam/GaussianSplattingSlam.hpp"
patch(cu, """        uint32_t nbInstances = *instanceCounterPtr.data_host();
        if (nbInstances > maxInstances_)""", """        uint32_t nbInstances = *instanceCounterPtr.data_host();
        peakInstances_ = std::max(peakInstances_, nbInstances);
        if (nbInstances > maxInstances_)""")
patch(gh, """        uint64_t droppedInstances_ = 0;
""", """        uint64_t droppedInstances_ = 0;
        uint32_t peakInstances_ = 0;
        // robocar26: track-area trimming (section 8)
        bool roiEnabled_ = false;
        float roiRadius_ = 3.0f, roiLookahead_ = 6.0f, roiZMin_ = -0.6f, roiZMax_ = 2.3f, roiMaxScale_ = 0.3f, roiStep_ = 0.25f;
        std::vector<float3> roiPtsHost_;
        thrust::device_vector<float3> roiPts_;
        uint64_t roiRemoved_ = 0;
""")
patch(gh, """        uint64_t droppedInstances() const { return droppedInstances_; }""", """        uint64_t droppedInstances() const { return droppedInstances_; }
        uint32_t peakInstances() const { return peakInstances_; }
        uint32_t instanceCapacity() const { return maxInstances_; }
        uint64_t roiRemoved() const { return roiRemoved_; }
        void configureRoi(bool enabled, float radius, float lookahead, float zMin, float zMax, float maxScale)
        {
            roiEnabled_ = enabled;
            roiRadius_ = radius;
            roiLookahead_ = lookahead;
            roiZMin_ = zMin;
            roiZMax_ = zMax;
            roiMaxScale_ = maxScale;
        }""")

# ---------------------------------------------------------------- 8. keep only the track area
# At every prune (each new keyframe): remove Gaussians that are
#   - below roi_z_min or above roi_z_max (world z is up: VIGS aligns it with gravity at start; 0 = the camera's
#     start height, so the floor is at about -0.18 m),
#   - bigger than roi_max_scale (huge blobs: background haze, not track detail),
#   - farther than roi_radius (sideways) from everywhere the camera has been (the track + the 2 m obstacle zone),
#     unless they are within roi_lookahead of the camera now (still ahead of the car, not yet driven past).
# Far walls and ceilings are where most floaters come from; each removal frees a slot under max_gaussians.
patch(cu, """    void GaussianSplattingSlam::prune()
    {""", """    // robocar26: section 8 (see patch_vigs.py)
    __global__ void roiPrune_kernel(unsigned int *nbRemoved, unsigned char *states, const float3 *positions,
                                    const float3 *scales, const float3 *pts, int nbPts, float3 cam,
                                    float radius2, float lookahead2, float zMin, float zMax, float maxScale,
                                    uint32_t nbGaussians)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= nbGaussians || states[idx] != 0)
            return;
        float3 p = positions[idx];
        float3 s = scales[idx];
        bool out = p.z < zMin || p.z > zMax || fmaxf(fmaxf(s.x, s.y), s.z) > maxScale;
        if (!out)
        {
            float dx = p.x - cam.x, dy = p.y - cam.y;
            bool near = dx * dx + dy * dy < lookahead2;
            for (int i = 0; i < nbPts && !near; i++)
            {
                dx = p.x - pts[i].x;
                dy = p.y - pts[i].y;
                near = dx * dx + dy * dy < radius2;
            }
            out = !near;
        }
        if (out)
        {
            states[idx] = 0xff;
            atomicAdd(nbRemoved, 1u);
        }
    }

    void GaussianSplattingSlam::prune()
    {""")
patch(cu, """            0.05f, // alpha threshold
            0.05f, // scale ratio
            nbGaussians);
""", """            0.05f, // alpha threshold
            0.05f, // scale ratio
            nbGaussians);

        if (roiEnabled_ && nbGaussians > 0)
        {
            const float3 c = cameraPose.position;
            bool newPlace = roiPtsHost_.size() < 4096;
            for (const float3 &q : roiPtsHost_)
                newPlace = newPlace && (q.x - c.x) * (q.x - c.x) + (q.y - c.y) * (q.y - c.y) > roiStep_ * roiStep_;
            if (newPlace)
            {
                roiPtsHost_.push_back(c);
                roiPts_ = roiPtsHost_;
            }
            instanceCounterPtr.download();
            const uint32_t before = *instanceCounterPtr.data_host();
            roiPrune_kernel<<<(nbGaussians + GSS_BLOCK_SIZE - 1) / GSS_BLOCK_SIZE, GSS_BLOCK_SIZE>>>(
                instanceCounterPtr.data(),
                thrust::raw_pointer_cast(states.data()),
                thrust::raw_pointer_cast(gaussians.positions.data()),
                thrust::raw_pointer_cast(gaussians.scales.data()),
                thrust::raw_pointer_cast(roiPts_.data()),
                (int)roiPts_.size(),
                c,
                roiRadius_ * roiRadius_,
                roiLookahead_ * roiLookahead_,
                roiZMin_, roiZMax_, roiMaxScale_,
                nbGaussians);
            instanceCounterPtr.download();
            roiRemoved_ += *instanceCounterPtr.data_host() - before;
        }
""")

# ---------------------------------------------------------------- 9. person / obstacle masks from the camera's model
# /oak/nn/classes (mono8, our oak_node: 0 nothing, 1 track, 2 obstacle, 3 person), nearest in time to the frame
# (within 0.25 s; the model runs on the camera, a frame or two behind). Depth is cleared (= no measurement):
#   - on people, grown by person_dilate_px (they move: they'd leave ghosts). No depth -> VIGS adds no Gaussians
#     there (it only densifies where depth >= 0.5 m) and the depth loss ignores them.
#   - on a ring of obstacle_edge_px around obstacles: stereo depth smears across object edges ("flying
#     pixels"), the usual source of floaters in front of cones and boxes. The obstacle's inside is kept.
patch(hpp, "#include <filesystem>", """#include <filesystem>
#include <deque>
#include <mutex>""")
patch(hpp, """        void saveSplat(const std::string &name);

    protected:""", """        void saveSplat(const std::string &name);
        void applyClassMask(cv::Mat &depth, double stamp);

    protected:
        std::deque<std::pair<double, cv::Mat>> classMasks_;
        std::mutex classMutex_;
        rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr classSub_;
        int personDilatePx_ = 9, obstacleEdgePx_ = 3;
        uint64_t maskedFrames_ = 0;""")
patch(node, """        saveTimer_ = this->create_wall_timer(""", """        this->declare_parameter<bool>("roi_enabled", true);
        this->declare_parameter<double>("roi_radius", 3.0);
        this->declare_parameter<double>("roi_lookahead", 6.0);
        this->declare_parameter<double>("roi_z_min", -0.6);
        this->declare_parameter<double>("roi_z_max", 2.3);
        this->declare_parameter<double>("roi_max_scale", 0.3);
        gss.configureRoi(this->get_parameter("roi_enabled").as_bool(),
                         (float)this->get_parameter("roi_radius").as_double(),
                         (float)this->get_parameter("roi_lookahead").as_double(),
                         (float)this->get_parameter("roi_z_min").as_double(),
                         (float)this->get_parameter("roi_z_max").as_double(),
                         (float)this->get_parameter("roi_max_scale").as_double());
        this->declare_parameter<int>("person_dilate_px", 9);  // < 0: don't mask people
        this->declare_parameter<int>("obstacle_edge_px", 3);  // 0: don't mask obstacle edges
        personDilatePx_ = (int)this->get_parameter("person_dilate_px").as_int();
        obstacleEdgePx_ = (int)this->get_parameter("obstacle_edge_px").as_int();
        classSub_ = this->create_subscription<sensor_msgs::msg::Image>("class_mask", rclcpp::SensorDataQoS().keep_last(5),
            [this](sensor_msgs::msg::Image::ConstSharedPtr m) {
                cv::Mat c;
                try
                {
                    c = cv_bridge::toCvCopy(m, "mono8")->image;
                }
                catch (cv_bridge::Exception &)
                {
                    return;
                }
                std::lock_guard<std::mutex> lk(classMutex_);
                classMasks_.emplace_back(rclcpp::Time(m->header.stamp).seconds(), c);
                while (classMasks_.size() > 8)
                    classMasks_.pop_front();
            });
        saveTimer_ = this->create_wall_timer(""")
patch(node, r'''", \"dropped_tile_entries\": " + std::to_string(gss.droppedInstances()) +''',
      r'''", \"dropped_tile_entries\": " + std::to_string(gss.droppedInstances()) +
                     ", \"peak_tile_entries\": " + std::to_string(gss.peakInstances()) +
                     ", \"tile_entry_capacity\": " + std::to_string(gss.instanceCapacity()) +
                     ", \"roi_removed\": " + std::to_string(gss.roiRemoved()) +
                     ", \"masked_frames\": " + std::to_string(maskedFrames_) +''')
patch(node, """                    depthImg.convertTo(m, CV_32FC1, 0.001);
                    depthImg = m;
                }""", """                    depthImg.convertTo(m, CV_32FC1, 0.001);
                    depthImg = m;
                }
                applyClassMask(depthImg, rclcpp::Time(msg_depth->header.stamp).seconds());""")
patch(node, """    void GaussianSplattingSlamNode::saveSplat(const std::string &name)""", """    void GaussianSplattingSlamNode::applyClassMask(cv::Mat &depth, double stamp)
    {
        cv::Mat cls;
        {
            std::lock_guard<std::mutex> lk(classMutex_);
            double best = 0.25;
            for (const auto &m : classMasks_)
                if (std::abs(m.first - stamp) < best)
                {
                    best = std::abs(m.first - stamp);
                    cls = m.second;
                }
        }
        if (cls.empty() || depth.empty())
            return;
        cv::Mat c, drop = cv::Mat::zeros(depth.size(), CV_8U);
        cv::resize(cls, c, depth.size(), 0, 0, cv::INTER_NEAREST);
        if (personDilatePx_ >= 0)
        {
            cv::Mat p = (c == 3);
            if (cv::countNonZero(p) > 0)
            {
                if (personDilatePx_ > 0)
                    cv::dilate(p, p, cv::getStructuringElement(cv::MORPH_ELLIPSE,
                                                               cv::Size(2 * personDilatePx_ + 1, 2 * personDilatePx_ + 1)));
                drop |= p;
            }
        }
        if (obstacleEdgePx_ > 0)
        {
            cv::Mat o = (c == 2);
            if (cv::countNonZero(o) > 0)
            {
                cv::Mat k = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(2 * obstacleEdgePx_ + 1, 2 * obstacleEdgePx_ + 1));
                cv::Mat d, e;
                cv::dilate(o, d, k);
                cv::erode(o, e, k);
                drop |= (d & ~e);
            }
        }
        if (cv::countNonZero(drop) == 0)
            return;
        depth = depth.clone(); // never write into the received message
        depth.setTo(0.f, drop);
        maskedFrames_++;
    }

    void GaussianSplattingSlamNode::saveSplat(const std::string &name)""")

# ---------------------------------------------------------------- 10. CUDA 13 / headless OpenCV build fixes
# opencv2/viz.hpp: only used by commented-out code; our OpenCV has no viz module (no VTK on the car).
patch("include/gaussian_splatting_slam/GaussianSplattingSlam.hpp", "#include <opencv2/viz.hpp>\n", "")
# cub::Max was removed in CUDA 13 (CCCL 3): use our own max functor.
patch("src/GaussianSplattingSlamKernels.cu", "            BlockReduce(temp_storage).Reduce(last_contributor, cub::Max());",
      "            BlockReduce(temp_storage).Reduce(last_contributor, RobocarMaxU32());")
patch("src/GaussianSplattingSlamKernels.cu", "        typedef cub::BlockReduce<uint32_t, GSS_BLOCK_X, cub::BLOCK_REDUCE_WARP_REDUCTIONS,",
      "        struct RobocarMaxU32\n        {\n            __device__ uint32_t operator()(uint32_t a, uint32_t b) const { return a > b ? a : b; }\n        };\n"
      "        typedef cub::BlockReduce<uint32_t, GSS_BLOCK_X, cub::BLOCK_REDUCE_WARP_REDUCTIONS,")

# CUDA 13's CUB sort stages the whole value in shared memory: sorting the Gaussians' zipped arrays (164 B each:
# position, scale, rotation, color, alpha, Adam state) by state needs 0xc600 B > 48 KB, and ptxas refuses. Sort
# 4-byte indices instead and gather each array into that order: same result, less temporary GPU memory.
patch("src/GaussianSplattingSlam.cu", "#include <thrust/scan.h>\n", """#include <thrust/scan.h>
#include <thrust/gather.h>
#include <thrust/sequence.h>
#include <thrust/copy.h>

namespace
{
    // robocar26: reorder v by idx (first n entries); see patch_vigs.py section 10
    template <class V>
    void robocarGather(thrust::device_vector<V> &v, const thrust::device_vector<uint32_t> &idx, size_t n)
    {
        thrust::device_vector<V> tmp(n);
        thrust::gather(idx.begin(), idx.begin() + n, v.begin(), tmp.begin());
        thrust::copy(tmp.begin(), tmp.end(), v.begin());
    }
}
""")
patch("src/GaussianSplattingSlam.cu", """        auto it = thrust::make_zip_iterator(thrust::make_tuple(
            gaussians.positions.begin(),
            gaussians.scales.begin(),
            gaussians.orientations.begin(),
            gaussians.colors.begin(),
            gaussians.alphas.begin(),
            adamStates.begin()));
        thrust::sort_by_key(states.begin(), states.begin() + nbGaussians,
                            it);
""", """        {
            thrust::device_vector<uint32_t> order(nbGaussians);
            thrust::sequence(order.begin(), order.end());
            thrust::stable_sort_by_key(states.begin(), states.begin() + nbGaussians, order.begin());
            robocarGather(gaussians.positions, order, nbGaussians);
            robocarGather(gaussians.scales, order, nbGaussians);
            robocarGather(gaussians.orientations, order, nbGaussians);
            robocarGather(gaussians.colors, order, nbGaussians);
            robocarGather(gaussians.alphas, order, nbGaussians);
            robocarGather(adamStates, order, nbGaussians);
        }
""", count=2)

# exportPLY packs 14 floats (56 B) per Gaussian but wrote nbGaussians * sizeof(Gaussian3D): 64 B with the float4's
# 16-byte alignment, reading 8 B per Gaussian past the end of the buffer: junk after the data (the PLY no longer
# matches its header) and a SIGBUS when the final save at shutdown ran off the mapped memory.
patch("src/GaussianSplattingSlam.cu", "of.write((char *)buffer_host.data(), nbGaussians * sizeof(Gaussian3D));",
      "of.write((char *)buffer_host.data(), (size_t)nbGaussians * 14 * sizeof(float));")

# ---------------------------------------------------------------- 12. mid-run crash: keyframe with nothing in view
# optimizeGaussians re-optimizes random older keyframes. When none of the current Gaussians project into that
# keyframe (track trimming, section 8, removed what it saw; or its depth was masked/empty), numBuckets is 0 and
# optimizeGaussiansPerGaussianPass is launched with a zero grid: "invalid argument", and CudaCheckError exits the
# node (found with compute-sanitizer memcheck on the real camera, 2026-12-07). Skip such a keyframe this round.
# Also: the two timing events were created on every call and never destroyed.
# The only active CudaCheckError reads the last launch error, so a zero-grid launch anywhere before it would kill
# the node the same way: prepareRasterization (all rendering, tracking included) launches with nbGaussians blocks.
patch(cu, """        computeScreenSpaceParamsAndHashes_kernel<<<(nbGaussians + 127) / 128, 128>>>(""",
      """        if (nbGaussians > 0) // robocar26: no zero-grid launch (section 12)
        computeScreenSpaceParamsAndHashes_kernel<<<(nbGaussians + 127) / 128, 128>>>(""")
patch(cu, """        uint32_t numBuckets = perTileBuckets[perTileBuckets.size() - 1];
""", """        uint32_t numBuckets = perTileBuckets[perTileBuckets.size() - 1];
        if (numBuckets == 0 || nbGaussians == 0)
        {
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
            return; // robocar26: nothing of the map in this keyframe's view (patch_vigs.py section 12)
        }
""")
patch(cu, """        cudaEventElapsedTime(&et, start, stop);
        // std::cout << "optimization2 iteration time : " << et << " ms" << std::endl;
    }""", """        cudaEventElapsedTime(&et, start, stop);
        // std::cout << "optimization2 iteration time : " << et << " ms" << std::endl;
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }""")

# ---------------------------------------------------------------- 11. clean exit (was SIGBUS, exit code -7)
# Upstream's teardown frees the same Ceres cost functions three times: ~GaussianSplattingSlam deletes GSPoseCost,
# then the ceres::Problem member (default TAKE_OWNERSHIP) and ~MarginalizationInfo (deletes every factor's
# cost_function) delete GSPoseCost, the IMU cost and the marginalization cost again; GSPoseCost's destructor
# then frees GPU buffers through freed memory. ~GaussianSplattingSlam also deleted GSPoseCost before stopping
# its optimization thread. Nothing after the final save matters (the OS and the driver reclaim all memory),
# so main() saves explicitly and leaves with _Exit, without running those destructors.
patch("src/gaussian_splatting_slam_node.cpp", """    rclcpp::spin(std::make_shared<GaussianSplattingSlamNode>());
    rclcpp::shutdown();
    """, """    auto node = std::make_shared<GaussianSplattingSlamNode>();
    rclcpp::spin(node);
    node->saveSplat("latest.ply"); // robocar26: the final save (see patch_vigs.py section 11)
    std::fflush(nullptr);
    rclcpp::shutdown();
    std::_Exit(0); // skip upstream's teardown: it frees the Ceres cost functions three times (SIGBUS)
    """)
patch("src/gaussian_splatting_slam_node.cpp", "int main(", "#include <cstdio>\n#include <cstdlib>\n\nint main(")
patch(node, """        saveSplat("latest.ply"); // robocar26: keep the map when stopped""",
      """        // robocar26: the final save is in main() (section 11); this destructor no longer runs""")

# ---------------------------------------------------------------- 13. every Gaussian-count launch guarded
# Section 12 guards the launches that crashed. Every other kernel sized by nbGaussians would fail the same way
# (zero grid -> "invalid argument" -> CudaCheckError exits) if the map is ever empty, e.g. right after the track
# trimming (section 8) removes everything: skip those launches when there are no Gaussians.
import re
_p = root / cu
_s = _p.read_text()
_s, _n = re.subn(r"\n(\s*)(?!if \(nbGaussians > 0\))(\w+<<<\(nbGaussians \+ )",
                 r"\n\1if (nbGaussians > 0) // robocar26: no zero-grid launch (section 13)\n\1\2", _s)
if _n < 10:
    sys.exit(f"patch_vigs: section 13 expected >= 10 nbGaussians launches, found {_n}")
_p.write_text(_s)

# ---------------------------------------------------------------- 14. camera pose from the car's EKF
# pose_source: vigs (upstream tracking), ekf (the EKF pose as is), ekf_refine (EKF + VIGS correction, rationed by
# distance driven). The node looks the pose up in TF (odom_frame -> the color image's frame) at each frame's stamp
# and hands it to compute(), whose odomPose argument upstream never used.
patch(gh, """        inline void setPoseIterations(int it) { poseIterations = it; }""",
      """        inline void setPoseIterations(int it) { poseIterations = it; }
        // robocar26 section 14: 0 = VIGS tracking, 1 = EKF pose, 2 = EKF pose + rationed VIGS correction
        inline void setPoseSource(int s, double perM, double degPerM, bool keyframesOnly)
        {
            poseSource_ = s; refinePerM_ = perM; refineRadPerM_ = degPerM * M_PI / 180.0;
            refineKeyframesOnly_ = keyframesOnly;
        }
        inline uint64_t refines() const { return refines_; }
        inline int poseSource() const { return poseSource_; }
        inline uint64_t refineLimited() const { return refineLimited_; }
        inline double correctionM() const { return corrP_.norm(); }
        inline double correctionDeg() const { return corrQ_.angularDistance(Eigen::Quaterniond::Identity()) * 180.0 / M_PI; }""")
patch(gh, """        double P_cur[7], P_prev[7];""",
      """        double P_cur[7], P_prev[7];
        // robocar26 section 14
        int poseSource_ = 0;
        double refinePerM_ = 0.02, refineRadPerM_ = 0.00873, accMoved_ = 0.0;
        bool refineKeyframesOnly_ = true;
        uint64_t refineLimited_ = 0, refines_ = 0;
        Eigen::Vector3d corrP_ = Eigen::Vector3d::Zero(), lastExtP_ = Eigen::Vector3d::Zero();
        Eigen::Quaterniond corrQ_ = Eigen::Quaterniond::Identity();
        bool haveLastExt_ = false;
        Pose3D predPose_;
        void camToImu(const Pose3D &cam, double *P);
        Pose3D imuToCam(const double *P) const;
        Pose3D predictFromExternal(const Pose3D &ext);
        void trackExternal(const Pose3D &ext);
        void rationRefinement(const Pose3D &ext);""")

patch(cu, """    void GaussianSplattingSlam::compute(const cv::Mat &rgbImg, const cv::Mat &depthImg, const Pose3D &odomPose)
    {""", """    // robocar26 section 14: camera pose (world from camera) <-> VIGS's IMU state (cam = imu * T_imu_cam)
    void GaussianSplattingSlam::camToImu(const Pose3D &cam, double *P)
    {
        Eigen::Quaterniond qc(cam.orientation.w, cam.orientation.x, cam.orientation.y, cam.orientation.z);
        qc.normalize();
        Eigen::Vector3d pc(cam.position.x, cam.position.y, cam.position.z);
        Eigen::Quaterniond qi = qc * q_imu_cam_.inverse();
        Eigen::Vector3d pi = pc - qi * t_imu_cam_;
        P[0] = pi.x(); P[1] = pi.y(); P[2] = pi.z();
        P[3] = qi.x(); P[4] = qi.y(); P[5] = qi.z(); P[6] = qi.w();
    }

    Pose3D GaussianSplattingSlam::imuToCam(const double *P) const
    {
        Eigen::Quaterniond qi(P[6], P[3], P[4], P[5]);
        qi.normalize();
        Eigen::Vector3d pc = Eigen::Vector3d(P[0], P[1], P[2]) + qi * t_imu_cam_;
        Eigen::Quaterniond qc = qi * q_imu_cam_;
        qc.normalize();
        Pose3D out;
        out.position = make_float3(pc.x(), pc.y(), pc.z());
        out.orientation = make_float4(qc.x(), qc.y(), qc.z(), qc.w());
        return out;
    }

    // the EKF pose with the correction learned so far (ekf: no correction)
    Pose3D GaussianSplattingSlam::predictFromExternal(const Pose3D &ext)
    {
        if (poseSource_ != 2)
            return ext;
        Eigen::Quaterniond qe(ext.orientation.w, ext.orientation.x, ext.orientation.y, ext.orientation.z);
        Eigen::Vector3d pe(ext.position.x, ext.position.y, ext.position.z);
        Eigen::Quaterniond q = corrQ_ * qe.normalized();
        Eigen::Vector3d p = corrQ_ * pe + corrP_;
        Pose3D out;
        out.position = make_float3(p.x(), p.y(), p.z());
        out.orientation = make_float4(q.x(), q.y(), q.z(), q.w());
        return out;
    }

    // distance the car drove (EKF) since the last alignment: the ration for the next one
    void GaussianSplattingSlam::trackExternal(const Pose3D &ext)
    {
        Eigen::Vector3d pe(ext.position.x, ext.position.y, ext.position.z);
        if (haveLastExt_)
            accMoved_ += (pe - lastExtP_).norm();
        lastExtP_ = pe;
        haveLastExt_ = true;
    }

    // ekf_refine, after an alignment: keep VIGS's change to the predicted pose only up to the ration (standing
    // still: none), then remember the correction (world: corrected = corr * EKF)
    void GaussianSplattingSlam::rationRefinement(const Pose3D &ext)
    {
        Eigen::Vector3d pe(ext.position.x, ext.position.y, ext.position.z);
        Eigen::Quaterniond qe(ext.orientation.w, ext.orientation.x, ext.orientation.y, ext.orientation.z);
        qe.normalize();
        Pose3D ref = imuToCam(P_cur);
        Eigen::Vector3d pr(ref.position.x, ref.position.y, ref.position.z), pp(predPose_.position.x, predPose_.position.y, predPose_.position.z);
        Eigen::Quaterniond qr(ref.orientation.w, ref.orientation.x, ref.orientation.y, ref.orientation.z);
        Eigen::Quaterniond qp(predPose_.orientation.w, predPose_.orientation.x, predPose_.orientation.y, predPose_.orientation.z);
        qr.normalize(); qp.normalize();
        double maxT = refinePerM_ * accMoved_, maxR = refineRadPerM_ * accMoved_;
        double dT = (pr - pp).norm(), dR = qr.angularDistance(qp);
        double k = 1.0;
        if (dT > maxT) k = std::min(k, dT > 1e-9 ? maxT / dT : 0.0);
        if (dR > maxR) k = std::min(k, dR > 1e-9 ? maxR / dR : 0.0);
        refines_++;
        if (k < 1.0)
        {
            refineLimited_++;
            pr = pp + k * (pr - pp);
            qr = qp.slerp(k, qr);
        }
        Pose3D cam;
        cam.position = make_float3(pr.x(), pr.y(), pr.z());
        cam.orientation = make_float4(qr.x(), qr.y(), qr.z(), qr.w());
        camToImu(cam, P_cur);
        cameraPose = cam;
        predPose_ = cam;                     // a second pass in the same frame starts from here, with what's left
        corrQ_ = (qr * qe.inverse()).normalized();
        corrP_ = pr - corrQ_ * pe;
        accMoved_ = 0.0;
    }

    void GaussianSplattingSlam::compute(const cv::Mat &rgbImg, const cv::Mat &depthImg, const Pose3D &odomPose)
    {""")

# first frame: start the map at the EKF pose
patch(cu, """            prevOdomPose = odomPose;

            std::cerr << "generate Gaussians" << std::endl;""",
      """            if (poseSource_ != 0) // robocar26 section 14: the map starts at the EKF pose
            {
                cameraPose = odomPose;
                camToImu(odomPose, P_cur);
                for (int i = 0; i < 7; i++)
                    P_prev[i] = P_cur[i];
            }
            prevOdomPose = odomPose;

            std::cerr << "generate Gaussians" << std::endl;""")

# ekf: no tracking at all; map at the EKF pose
patch(cu, """        } // firstImage

        if (preint->is_initialized)
        {""", """        } // firstImage

        if (poseSource_ == 1) // robocar26 section 14: camera at the EKF pose; VIGS only maps
        {
            cameraPose = odomPose;
            camToImu(odomPose, P_cur);
            removeOutliers();
            float covisRatio = computeCovisibilityRatio(keyframes[currentKeyframe]);
            if (covisRatio < covisibilityThreshold)
            {
                std::cerr << "New keyframe (EKF pose)" << std::endl;
                prune();
                addKeyframe();
                densify(keyframes[currentKeyframe]);
            }
            trackExternal(odomPose);
            for (int i = 0; i < 7; i++)
                P_prev[i] = P_cur[i];
            Eigen::Map<Eigen::VectorXd> VB_cur_eig(VB_cur, 9);
            preint->init(last_imu.Acc, last_imu.Gyro, VB_cur_eig.segment(3, 3), VB_cur_eig.segment(6, 3),
                         last_imu.acc_n, last_imu.gyr_n, last_imu.acc_w, last_imu.gyr_w);
        }
        else if (preint->is_initialized)
        {""")

# ekf_refine: start the alignment from the (corrected) EKF pose instead of the IMU prediction
patch(cu, """            P_cur_eig = Pj;
            Q_cur_eig = Qj;
            V_cur_eig = Vj;
""", """            P_cur_eig = Pj;
            Q_cur_eig = Qj;
            V_cur_eig = Vj;
            if (poseSource_ == 2) // robocar26 section 14: start from the EKF pose (+ correction so far)
            {
                trackExternal(odomPose);
                predPose_ = predictFromExternal(odomPose);
                camToImu(predPose_, P_cur);
                Pj = P_cur_eig;
                Qj = Q_cur_eig;
            }
""")
# keyframes only: no per-frame alignment (the EKF + correction so far is the pose between keyframes)
patch(cu, """            for (int l = nbPyrLevels - 1; l >= 1; l--)
            {
                GSPoseCost->update(l);
                Solve(options, &problem, &summary);
            }""", """            if (!(poseSource_ == 2 && refineKeyframesOnly_)) // robocar26 section 14
            for (int l = nbPyrLevels - 1; l >= 1; l--)
            {
                GSPoseCost->update(l);
                Solve(options, &problem, &summary);
            }""")
# ... and ration the change after each alignment
patch(cu, """            Eigen::Vector3f imu_trans = Eigen::Vector3f(P_cur[0], P_cur[1], P_cur[2]);""",
      """            if (poseSource_ == 2 && !refineKeyframesOnly_)
                rationRefinement(odomPose); // robocar26 section 14
            Eigen::Vector3f imu_trans = Eigen::Vector3f(P_cur[0], P_cur[1], P_cur[2]);""")
patch(cu, """                imu_trans = Eigen::Vector3f(P_cur[0], P_cur[1], P_cur[2]);""",
      """                if (poseSource_ == 2) // robocar26 section 14: the keyframe alignment is rationed too
                    rationRefinement(odomPose);
                imu_trans = Eigen::Vector3f(P_cur[0], P_cur[1], P_cur[2]);""")

# node: parameters, TF lookup per frame, pose into compute(), status
patch(hpp, """        uint64_t framesDone_ = 0;""", """        uint64_t framesDone_ = 0;
        int poseSource_ = 0;                // robocar26 section 14
        std::string odomFrame_ = "odom";
        Pose3D extPose_ = {{0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 1.f}};
        uint64_t poseMisses_ = 0;""")
patch(node, """        this->declare_parameter<std::string>("pose_estimation_method", std::string("full"));""",
      """        // robocar26 section 14: where the camera pose comes from (vigs | ekf | ekf_refine)
        this->declare_parameter<std::string>("pose_source", std::string("vigs"));
        this->declare_parameter<std::string>("odom_frame", std::string("odom"));
        this->declare_parameter<double>("refine_per_m", 0.02);
        this->declare_parameter<double>("refine_deg_per_m", 0.5);
        this->declare_parameter<bool>("refine_keyframes_only", true);
        {
            std::string ps = this->get_parameter("pose_source").as_string();
            poseSource_ = ps == "ekf" ? 1 : ps == "ekf_refine" ? 2 : 0;
            if (poseSource_ == 0 && ps != "vigs")
                RCLCPP_WARN(this->get_logger(), "unknown pose_source '%s': using VIGS's own tracking", ps.c_str());
            odomFrame_ = this->get_parameter("odom_frame").as_string();
            gss.setPoseSource(poseSource_, this->get_parameter("refine_per_m").as_double(),
                              this->get_parameter("refine_deg_per_m").as_double(),
                              this->get_parameter("refine_keyframes_only").as_bool());
            RCLCPP_INFO(this->get_logger(), "camera pose from: %s", poseSource_ == 0 ? "VIGS tracking" :
                        poseSource_ == 1 ? "the EKF (TF)" : "the EKF (TF) + rationed VIGS correction");
        }
        this->declare_parameter<std::string>("pose_estimation_method", std::string("full"));""")
patch(node, """        if (imu_initialized && gss.isInitialized())
        {
            // RCLCPP_WARN(this->get_logger(), " RGB callback ");""",
      """        if (imu_initialized && gss.isInitialized())
        {
            if (poseSource_ != 0) // robocar26 section 14: the EKF's camera pose at this frame's time
            {
                try
                {
                    auto tr = tfBuffer->lookupTransform(odomFrame_, msg_rgb->header.frame_id, msg_rgb->header.stamp,
                                                        rclcpp::Duration::from_seconds(0.15));
                    extPose_.position.x = tr.transform.translation.x;
                    extPose_.position.y = tr.transform.translation.y;
                    extPose_.position.z = tr.transform.translation.z;
                    extPose_.orientation.x = tr.transform.rotation.x;
                    extPose_.orientation.y = tr.transform.rotation.y;
                    extPose_.orientation.z = tr.transform.rotation.z;
                    extPose_.orientation.w = tr.transform.rotation.w;
                }
                catch (const tf2::TransformException &e)
                {
                    poseMisses_++;
                    RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                                         "no %s pose for a frame (%s): skipped", odomFrame_.c_str(), e.what());
                    return;
                }
            }
            // RCLCPP_WARN(this->get_logger(), " RGB callback ");""")
patch(node, "gss.compute(rgbDownsampleImg, depthDownsampleImg, odomPose_init);",
      "gss.compute(rgbDownsampleImg, depthDownsampleImg, poseSource_ != 0 ? extPose_ : odomPose_init); // section 14")
patch(node, "gss.compute(localRgbImg, localDepthImg, odomPose_init);",
      "gss.compute(localRgbImg, localDepthImg, poseSource_ != 0 ? extPose_ : odomPose_init); // section 14")
patch(node, """                     ", \\"masked_frames\\": " + std::to_string(maskedFrames_) +""",
      """                     ", \\"masked_frames\\": " + std::to_string(maskedFrames_) +
                     ", \\"pose_source\\": " + std::to_string(poseSource_) +
                     ", \\"pose_misses\\": " + std::to_string(poseMisses_) +
                     ", \\"refines\\": " + std::to_string(gss.refines()) +
                     ", \\"refine_limited\\": " + std::to_string(gss.refineLimited()) +
                     ", \\"correction_m\\": " + std::to_string(gss.correctionM()) +
                     ", \\"correction_deg\\": " + std::to_string(gss.correctionDeg()) +""")

print("patch_vigs: all changes applied")
