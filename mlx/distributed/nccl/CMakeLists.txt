# [OLLAMA LOCAL PATCH] Enable the NCCL backend on Windows when a compatible
# NCCL build is provided (e.g. NVIDIA/nccl PR #1922). Upstream disables this
# because NCCL has no official Windows binaries and nccl.cpp used POSIX sockets.
if(MLX_BUILD_CUDA)
  find_package(NCCL)
  if(NCCL_FOUND)
    target_link_libraries(mlx PRIVATE ${NCCL_LIBRARIES})
    target_include_directories(mlx PRIVATE ${NCCL_INCLUDE_DIRS})
    target_sources(mlx PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/nccl.cpp)
    if(WIN32)
      target_link_libraries(mlx PRIVATE ws2_32)
    endif()
  else()
    target_sources(mlx PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/no_nccl.cpp)
  endif()
else()
  target_sources(mlx PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/no_nccl.cpp)
endif()
