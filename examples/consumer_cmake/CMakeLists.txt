cmake_minimum_required(VERSION 3.20)
project(NanoArmorVisionConsumer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(NanoArmorVision CONFIG REQUIRED)

add_executable(consumer_smoke main.cpp)
target_link_libraries(consumer_smoke PRIVATE NanoArmorVision::nano_armor_vision)
