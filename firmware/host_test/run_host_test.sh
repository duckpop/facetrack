#!/usr/bin/env bash
# Build and run the ESP32 sketch on the desktop (needs g++; MAVLink build needs pymavlink).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
g++ -std=c++17 -O1 -Wall -Wno-unused-variable -Istubs -o build/parity parity.cpp
g++ -std=c++17 -O1 -Wall -Wno-unused-variable -Istubs -o build/ctlparity ctlparity.cpp
g++ -std=c++17 -O1 -Wall -Wno-unused-variable -Istubs -o build/sim_face sim_main.cpp
if python3 -c "import pymavlink" 2>/dev/null; then
  D=$(python3 -c "import pymavlink,os;print(os.path.dirname(pymavlink.__file__))")/dialects/v20
  [ -d build/mavlink ] || python3 -m pymavlink.tools.mavgen --lang=C --wire-protocol=2.0 --output=build/mavlink "$D/common.xml" >/dev/null
  g++ -std=c++17 -O1 -Wall -Wno-unused-variable -Wno-address-of-packed-member -Istubs -Ibuild/mavlink \
      -DUSE_MAVLINK=1 -o build/sim_mav sim_main.cpp
  g++ -std=c++17 -O1 -Wall -Wno-unused-variable -Wno-address-of-packed-member -Istubs -Ibuild/mavlink \
      -DUSE_MAVLINK=1 -DMODEL_KIND=1 -o build/sim_mav_person sim_main.cpp
fi
g++ -std=c++17 -O1 -Wall -Wno-unused-variable -Istubs -DMODEL_KIND=2 -o build/sim_pose sim_main.cpp
echo built
