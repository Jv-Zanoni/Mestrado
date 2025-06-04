#!/bin/bash
cd ~/ros2_ws || exit
colcon build --packages-select my_robot_sim
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ros2 run my_robot_sim robot_node
