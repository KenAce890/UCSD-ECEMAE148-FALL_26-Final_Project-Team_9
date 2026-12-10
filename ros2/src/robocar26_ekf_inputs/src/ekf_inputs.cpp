// C++ port of robocar26_localization/ekf_inputs.py: same node name, topics, parameters and math.
// The Python node spent ~8 % of the Nano (bench2, 2026-12-09), mostly on the ~400 camera-IMU messages per second.
//
// Prepares the EKF's inputs, with honest uncertainties (covariances):
//   /odom (VESC wheel odometry)  -> /wheel/odom : forward speed, sideways speed = 0, turn rate from the steering (rough),
//                                                 uncertainty grows with speed
//   /oak/imu/data (camera IMU)   -> /imu/yaw    : the car's turn rate from the gyro, in base_link, averaged to imu_out_hz
//   /slam/odom (visual odometry) -> /vo/odom    : speeds seen by the camera (from its poses by default); lost / implausible
//                                                 frames dropped, uncertainty never below a floor
// "Up" is measured from gravity while the car stands still, so no camera mounting angles are needed. The gyro bias is
// measured at the start and re-measured whenever the car is stopped. Until then /imu/yaw is not published.
//
// Keep this file and ekf_inputs.py in step (tests/ekf_inputs_compare.sh checks they agree on a recording).
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/imu.hpp"
#include "std_msgs/msg/string.hpp"

using nav_msgs::msg::Odometry;
using sensor_msgs::msg::Imu;

namespace
{
double mono_now()  // like Python's time.monotonic()
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
double sq(double x) { return x * x; }
}  // namespace

class EkfInputs : public rclcpp::Node
{
public:
  EkfInputs() : Node("ekf_inputs")
  {
    gyro_std_ = num("gyro_std", 0.01);              // rad/s
    still_speed_ = num("still_speed", 0.02);        // m/s
    still_time_ = num("still_time", 1.0);           // s stopped before re-measuring
    calib_samples_ = static_cast<size_t>(num("calib_samples", 100));
    imu_out_hz_ = num("imu_out_hz", 50.0);          // turn rate averaged and sent at this rate
    bias_rate_ = num("bias_rate", 0.005);           // how fast the bias follows when stopped
    vo_max_speed_ = num("vo_max_speed", 3.0);
    vo_from_pose_ = declare_parameter("vo_speed_from_pose", true);  // cuVSLAM's twist reads ~10 % low, its poses are right
    vo_pose_dt_ = num("vo_pose_dt", 0.12);

    moving_t_ = mono_now();

    wheel_pub_ = create_publisher<Odometry>("wheel/odom", 10);
    imu_pub_ = create_publisher<Imu>("imu/yaw", rclcpp::SensorDataQoS());
    status_pub_ = create_publisher<std_msgs::msg::String>("~/status", 10);
    odom_sub_ = create_subscription<Odometry>("odom", 10, [this](Odometry::ConstSharedPtr m) { on_odom(*m); });
    imu_sub_ = create_subscription<Imu>("oak/imu/data", rclcpp::SensorDataQoS(), [this](Imu::ConstSharedPtr m) { on_imu(*m); });
    vo_pub_ = create_publisher<Odometry>("vo/odom", 10);
    vo_sub_ = create_subscription<Odometry>("slam/odom", 10, [this](Odometry::ConstSharedPtr m) { on_vo(*m); });
    RCLCPP_INFO(get_logger(), "keep the car still for a second to measure the gyro...");
  }

private:
  // a number parameter that may be given as an int or a float in the YAML (Python accepts both)
  double num(const std::string & name, double def)
  {
    rcl_interfaces::msg::ParameterDescriptor d;
    d.dynamic_typing = true;
    auto v = declare_parameter(name, rclcpp::ParameterValue(def), d);
    if (v.get_type() == rclcpp::ParameterType::PARAMETER_INTEGER) {return static_cast<double>(v.get<int64_t>());}
    return v.get<double>();
  }

  bool still() const
  {
    const double now = mono_now();
    return have_speed_ && now - speed_t_ < 0.5 && now - moving_t_ >= still_time_;
  }

  void on_odom(const Odometry & msg)
  {
    const double v = msg.twist.twist.linear.x, w = msg.twist.twist.angular.z;
    const double now = mono_now();
    speed_ = v; speed_t_ = now; have_speed_ = true;
    if (std::abs(v) > still_speed_) {moving_t_ = now;}
    Odometry out;
    out.header = msg.header;
    out.child_frame_id = msg.child_frame_id.empty() ? "base_link" : msg.child_frame_id;
    out.pose = msg.pose;
    out.twist.twist.linear.x = v;
    out.twist.twist.linear.y = 0.0;
    out.twist.twist.angular.z = w;
    auto & c = out.twist.covariance;
    c.fill(0.0);
    c[0] = sq(0.05 + 0.10 * std::abs(v));    // forward speed
    c[7] = sq(0.02 + 0.05 * std::abs(v));    // sideways speed (should be ~0)
    c[14] = c[21] = c[28] = 1e3;             // z, roll rate, pitch rate: not measured
    c[35] = sq(0.10 + 0.30 * std::abs(w));   // turn rate from steering: rough
    wheel_pub_->publish(out);
  }

  void on_vo(const Odometry & msg)
  {
    double tx = msg.twist.twist.linear.x, ty = msg.twist.twist.linear.y, tz = msg.twist.twist.angular.z;
    const auto & q = msg.pose.pose.orientation;
    const bool lost = msg.pose.covariance[0] >= 999 || (q.w == 0 && q.z == 0);  // RTAB-Map: null + 9999 when lost
    if (lost || !std::isfinite(tx) || !std::isfinite(ty) || !std::isfinite(tz) || std::hypot(tx, ty) > vo_max_speed_) {
      ++vo_lost_;
      return;
    }
    builtin_interfaces::msg::Time stamp = msg.header.stamp;
    if (vo_from_pose_) {
      const auto & p = msg.pose.pose.position;
      const double st = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9;
      const double yaw = std::atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z));
      const std::array<double, 4> cur{st, p.x, p.y, yaw};
      if (!vo_prev_ || st <= (*vo_prev_)[0] || st - (*vo_prev_)[0] > 1.0) {
        vo_prev_ = cur;
        return;
      }
      const auto prev = *vo_prev_;
      const double dt = st - prev[0];
      if (dt < vo_pose_dt_) {return;}        // wait for a long enough baseline (keeps noise down)
      vo_prev_ = cur;
      const double dx = p.x - prev[1], dy = p.y - prev[2];
      const double dyaw = std::atan2(std::sin(yaw - prev[3]), std::cos(yaw - prev[3]));
      const double ym = prev[3] + dyaw / 2;  // heading halfway through: body-frame speed on a curve
      const double vx = (std::cos(ym) * dx + std::sin(ym) * dy) / dt;
      const double vy = (-std::sin(ym) * dx + std::cos(ym) * dy) / dt;
      if (std::hypot(vx, vy) > vo_max_speed_) {
        ++vo_lost_;
        return;
      }
      tx = vx; ty = vy; tz = dyaw / dt;
      const double mid = st - dt / 2;        // it's the average speed over the interval: stamp its middle
      stamp.sec = static_cast<int32_t>(mid);
      stamp.nanosec = static_cast<uint32_t>(std::fmod(mid, 1.0) * 1e9);
    }
    ++vo_ok_;
    Odometry out;
    out.header.stamp = stamp;
    out.header.frame_id = "odom";
    out.child_frame_id = "base_link";
    out.twist.twist.linear.x = tx;
    out.twist.twist.linear.y = ty;
    out.twist.twist.angular.z = tz;
    const double v = std::abs(tx);
    auto & c = out.twist.covariance;
    c.fill(0.0);
    c[0] = std::max(msg.twist.covariance[0], sq(0.03 + 0.05 * v));
    c[7] = std::max(msg.twist.covariance[7], sq(0.03 + 0.05 * v));
    c[14] = c[21] = c[28] = 1e3;
    c[35] = std::max(msg.twist.covariance[35], sq(0.03 + 0.1 * std::abs(tz)));
    vo_pub_->publish(out);
  }

  void on_imu(const Imu & msg)
  {
    const std::array<double, 3> g{msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z};
    const std::array<double, 3> a{msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z};
    if (!bias_) {
      if (still()) {
        calib_.push_back({g[0], g[1], g[2], a[0], a[1], a[2]});
        if (calib_.size() >= calib_samples_) {finish_calibration();}
      } else {
        calib_.clear();
      }
      return;
    }
    auto & b = *bias_;
    auto & u = up_;
    if (still()) {  // standing still: slowly re-measure bias and up
      const double k = bias_rate_;
      for (int i = 0; i < 3; ++i) {b[i] = (1 - k) * b[i] + k * g[i];}
      const double n = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
      if (8.0 < n && n < 11.5) {
        for (int i = 0; i < 3; ++i) {u[i] = (1 - k) * u[i] + k * a[i] / n;}
        const double m = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
        for (int i = 0; i < 3; ++i) {u[i] /= m;}
      }
    }
    const double yaw_rate = u[0] * (g[0] - b[0]) + u[1] * (g[1] - b[1]) + u[2] * (g[2] - b[2]);
    acc_rate_ += yaw_rate;
    acc_n_ += 1;
    const double t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9;
    if (imu_out_hz_ > 0 && last_out_ && t - *last_out_ < 1.0 / imu_out_hz_ && t >= *last_out_) {return;}
    last_out_ = t;
    const double avg = acc_rate_ / acc_n_;  // average since the last one sent
    acc_rate_ = 0.0;
    acc_n_ = 0;
    Imu out;
    out.header.stamp = msg.header.stamp;
    out.header.frame_id = "base_link";
    out.orientation_covariance[0] = -1.0;          // no orientation
    out.linear_acceleration_covariance[0] = -1.0;  // no acceleration
    out.angular_velocity.z = avg;
    out.angular_velocity_covariance = {1e6, 0.0, 0.0, 0.0, 1e6, 0.0, 0.0, 0.0, sq(gyro_std_)};
    imu_pub_->publish(out);
  }

  void finish_calibration()
  {
    const double n = static_cast<double>(calib_.size());
    std::array<double, 6> mean{};
    for (const auto & s : calib_) {for (int i = 0; i < 6; ++i) {mean[i] += s[i];}}
    for (auto & m : mean) {m /= n;}
    double noise = 0.0;  // largest per-axis standard deviation of the gyro (numpy std, ddof 0)
    for (int i = 0; i < 3; ++i) {
      double v = 0.0;
      for (const auto & s : calib_) {v += sq(s[i] - mean[i]);}
      noise = std::max(noise, std::sqrt(v / n));
    }
    const double gn = std::sqrt(sq(mean[3]) + sq(mean[4]) + sq(mean[5]));
    bias_ = std::array<double, 3>{mean[0], mean[1], mean[2]};
    up_ = {mean[3] / gn, mean[4] / gn, mean[5] / gn};
    calib_.clear();
    calib_.shrink_to_fit();
    RCLCPP_INFO(get_logger(),
      "gyro measured: bias [%.4f %.4f %.4f] rad/s, noise %.4f rad/s, gravity %.2f m/s², up = [%.3f %.3f %.3f] (camera frame)",
      mean[0], mean[1], mean[2], noise, gn, up_[0], up_[1], up_[2]);
    std_msgs::msg::String s;
    s.data = "ready";
    status_pub_->publish(s);
  }

  double gyro_std_, still_speed_, still_time_, imu_out_hz_, bias_rate_, vo_max_speed_, vo_pose_dt_;
  size_t calib_samples_;
  bool vo_from_pose_;
  double acc_rate_ = 0.0;
  int64_t acc_n_ = 0;
  std::optional<double> last_out_;
  std::optional<std::array<double, 4>> vo_prev_;
  int64_t vo_ok_ = 0, vo_lost_ = 0;
  double speed_ = 0.0, speed_t_ = 0.0, moving_t_ = 0.0;
  bool have_speed_ = false;
  std::optional<std::array<double, 3>> bias_;
  std::array<double, 3> up_{0.0, 0.0, 1.0};
  std::vector<std::array<double, 6>> calib_;

  rclcpp::Publisher<Odometry>::SharedPtr wheel_pub_, vo_pub_;
  rclcpp::Publisher<Imu>::SharedPtr imu_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
  rclcpp::Subscription<Odometry>::SharedPtr odom_sub_, vo_sub_;
  rclcpp::Subscription<Imu>::SharedPtr imu_sub_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<EkfInputs>());
  rclcpp::shutdown();
  return 0;
}
