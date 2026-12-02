# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
# Upstream's example system port with its monotonic clock replaced by the sample clock, so log limiting and every
# other clock reading follow simulated time instead of the faster-than-real-time wall clock.
add_library(opennmsmodem_port_system STATIC ${OPENNMSMODEM_DIR}/port/system/example/port_system_example.c
            ${CMAKE_CURRENT_LIST_DIR}/sample_clock.c)
set_source_files_properties(${OPENNMSMODEM_DIR}/port/system/example/port_system_example.c PROPERTIES
                            COMPILE_DEFINITIONS opennmsmodem_system_mono_ns=opennmsmodem_example_wall_ns)
target_include_directories(opennmsmodem_port_system PUBLIC ${OPENNMSMODEM_DIR}/port/system ${CMAKE_CURRENT_LIST_DIR})
target_link_libraries(opennmsmodem_port_system PUBLIC Threads::Threads PRIVATE opennmsmodem_flags)
