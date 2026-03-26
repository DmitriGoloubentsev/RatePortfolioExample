cmake_minimum_required(VERSION 3.16)
project(RatePortfolioDemo CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# AADC location — default to AADC-Demo/aadc in this directory
if(NOT DEFINED AADC_DIR)
    set(AADC_DIR "${CMAKE_SOURCE_DIR}/AADC-Demo/aadc")
endif()

message(STATUS "AADC_DIR: ${AADC_DIR}")

add_executable(rate_portfolio_demo src/main.cpp)

target_include_directories(rate_portfolio_demo SYSTEM PRIVATE
    ${AADC_DIR}/include
)

target_include_directories(rate_portfolio_demo PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    /usr/include/eigen3
)

target_compile_options(rate_portfolio_demo PRIVATE
    -march=haswell
    -O2 -g
)

target_link_directories(rate_portfolio_demo PRIVATE ${AADC_DIR}/lib)
target_link_libraries(rate_portfolio_demo PRIVATE aadc-avx2)
