# VIGS-Fusion (live Gaussian-splatting SLAM, CUDA) on the car's Jetson, in its own image and container so the
# driving image stays untouched. Built on robocar26:latest (ROS 2 Jazzy + CUDA 13.2 from the cuVSLAM step).
#   docker build -t robocar26-vigs:latest ros2/docker/vigs        (./robocar26.sh vigs does it the first time)
# Takes 1-3 hours on the Orin Nano (OpenCV's CUDA modules are the long part). Everything goes to /opt/vigs.
FROM robocar26:latest
# OpenCV 4.x after 4.13.0: 4.13.0's CUDA code doesn't compile with CUDA 13.2's Thrust/CCCL (fixed on 4.x)
ARG OPENCV_COMMIT=5424990fb2efea8e62ca8dc2d24bb976df14be0c
ARG CONTRIB_COMMIT=2f5266f0489c8d32f23ce6d564a67ea7b2278a35
ARG VIGS_COMMIT=master
ARG JOBS=3
ENV CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH

RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake git wget unzip \
      libeigen3-dev libgoogle-glog-dev libgflags-dev libblas-dev liblapack-dev \
      libjpeg-dev libpng-dev libtiff-dev python3-numpy python3-dev libboost-python-dev \
      ros-jazzy-message-filters ros-jazzy-image-transport ros-jazzy-tf2-eigen ros-jazzy-tf2-geometry-msgs \
      ros-jazzy-compressed-image-transport ros-jazzy-compressed-depth-image-transport \
 && rm -rf /var/lib/apt/lists/*

# OpenCV with CUDA (only the modules VIGS + cv_bridge + image_geometry use), Orin = compute capability 8.7.
# Own prefix: the system OpenCV 4.6 that the rest of the image uses stays as it is.
RUN mkdir -p /tmp/cv && cd /tmp/cv \
 && git clone -q --filter=blob:none -b 4.x https://github.com/opencv/opencv.git && git -C opencv checkout -q ${OPENCV_COMMIT} \
 && git clone -q --filter=blob:none -b 4.x https://github.com/opencv/opencv_contrib.git && git -C opencv_contrib checkout -q ${CONTRIB_COMMIT} \
 && cmake -S opencv -B build -D CMAKE_BUILD_TYPE=Release -D CMAKE_INSTALL_PREFIX=/opt/vigs/opencv \
      -D OPENCV_EXTRA_MODULES_PATH=/tmp/cv/opencv_contrib/modules \
      -D BUILD_LIST=core,imgproc,imgcodecs,highgui,calib3d,features2d,flann,cudev,cudaarithm,cudaimgproc,cudawarping,cudafilters \
      -D WITH_CUDA=ON -D CUDA_ARCH_BIN=8.7 -D CUDA_ARCH_PTX= -D WITH_CUDNN=OFF -D OPENCV_DNN_CUDA=OFF \
      -D WITH_GTK=OFF -D WITH_QT=OFF -D WITH_OPENGL=OFF -D BUILD_opencv_python3=OFF \
      -D BUILD_TESTS=OFF -D BUILD_PERF_TESTS=OFF -D BUILD_EXAMPLES=OFF -D BUILD_DOCS=OFF \
 && cmake --build build -j ${JOBS} && cmake --install build && rm -rf /tmp/cv

# Ceres 2.0.0: VIGS uses ceres::LocalParameterization (gone in Ceres 2.2 = Ubuntu's). It only solves with
# DENSE_QR, so no SuiteSparse/CXSparse (saves an hour of building).
RUN cd /tmp && git clone -q --depth 1 -b 2.0.0 https://github.com/ceres-solver/ceres-solver.git \
 && cmake -S ceres-solver -B ceres-build -D CMAKE_BUILD_TYPE=Release -D CMAKE_INSTALL_PREFIX=/opt/vigs/ceres \
      -D BUILD_TESTING=OFF -D BUILD_EXAMPLES=OFF -D BUILD_BENCHMARKS=OFF -D BUILD_SHARED_LIBS=ON \
      -D SUITESPARSE=OFF -D CXSPARSE=OFF -D LAPACK=ON -D EIGENSPARSE=ON \
 && cmake --build ceres-build -j ${JOBS} && cmake --install ceres-build && rm -rf /tmp/ceres-*

ENV LD_LIBRARY_PATH=/opt/vigs/opencv/lib:/opt/vigs/ceres/lib:/opt/vigs/ws/install/lib

# workspace: cv_bridge + image_geometry against the CUDA OpenCV, then VIGS-Fusion with our patches
COPY patch_vigs.py /opt/vigs/patch_vigs.py
RUN mkdir -p /opt/vigs/ws/src && cd /opt/vigs/ws/src \
 && git clone -q --depth 1 -b jazzy https://github.com/ros-perception/vision_opencv.git \
 && git clone -q https://github.com/AbdoullahNdoye/VIGS-Fusion.git vigs_fusion && cd vigs_fusion && git checkout -q ${VIGS_COMMIT} \
 && python3 /opt/vigs/patch_vigs.py /opt/vigs/ws/src/vigs_fusion \
 && touch /opt/vigs/ws/src/vigs_fusion/include/cuda_utils/COLCON_IGNORE
# CUDA 13 keeps Thrust/CUB/libcu++ under include/cccl: nvcc finds them, plain C++ files that include thrust don't
ARG CCCL_FLAGS="-I/usr/local/cuda/include/cccl -I/usr/local/cuda/include"
# cuda_utils sits inside the vigs_fusion package (colcon doesn't look there) and VIGS links its build folder
# directly: build it there for the Orin (the shipped .so is x86-64) and install it where find_package sees it.
RUN . /opt/ros/jazzy/setup.sh && cd /opt/vigs/ws/src/vigs_fusion/include/cuda_utils \
 && rm -rf build && cmake -S . -B build -D CMAKE_BUILD_TYPE=Release -D CMAKE_CUDA_ARCHITECTURES=87 \
      -D CMAKE_INSTALL_PREFIX=/opt/vigs/ws/install -D BUILD_TESTING=OFF -D CMAKE_CXX_FLAGS="${CCCL_FLAGS}" \
 && cmake --build build -j ${JOBS} && cmake --install build
# colcon otherwise runs one compile per CPU core. VIGS's big .cu files take 3-5 GB each to compile: even 2 at once froze
# the 8 GB Nano (no swap). Build with swap on (see README) and 1 job.
ARG VIGS_JOBS=1
RUN . /opt/ros/jazzy/setup.sh && cd /opt/vigs/ws \
 && MAKEFLAGS="-j${VIGS_JOBS}" colcon build --executor sequential --merge-install --packages-up-to vigs_fusion --cmake-args -D CMAKE_BUILD_TYPE=Release \
      -D OpenCV_DIR=/opt/vigs/opencv/lib/cmake/opencv4 -D Ceres_DIR=/opt/vigs/ceres/lib/cmake/Ceres \
      -D CMAKE_CUDA_ARCHITECTURES=87 -D BUILD_TESTING=OFF -D CMAKE_PREFIX_PATH="/opt/vigs/ws/install;/opt/vigs/ceres" \
      -D CMAKE_CXX_FLAGS="${CCCL_FLAGS}" \
 && rm -rf build log
