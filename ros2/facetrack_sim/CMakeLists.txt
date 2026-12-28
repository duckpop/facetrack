cmake_minimum_required(VERSION 3.16)
project(facetrack_sim NONE)
find_package(ament_cmake REQUIRED)

# The second person: the same model with a red sweater instead of a green one.
set(red ${CMAKE_CURRENT_BINARY_DIR}/walk_red.dae)
execute_process(
  COMMAND sed "s/0.09837106 0.254824 0.07500499 1/0.45 0.03 0.03 1/" ${CMAKE_CURRENT_SOURCE_DIR}/models/person/walk.dae
  OUTPUT_FILE ${red} COMMAND_ERROR_IS_FATAL ANY)

install(DIRECTORY launch worlds models DESTINATION share/${PROJECT_NAME})
install(FILES ${red} DESTINATION share/${PROJECT_NAME}/models/person)
ament_package()
