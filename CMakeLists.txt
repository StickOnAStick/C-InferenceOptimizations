cmake_minimum_required(VERSION 3.22)
project(CacheLineTests LANGUAGES CXX)

SET(CMAKE_CXX_STANDARD 20)

SET(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS} -O3 -march=native -ffast-math -funroll-loops")
SET(CMAKE_CXX_FLAGS_DEBUG   "${CMAKE_CXX_FLAGS} -O0")

add_executable(CacheLineTests src/main.cc)