# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
add_library(opennmsmodem_port_audio STATIC ${CMAKE_CURRENT_LIST_DIR}/port_audio_none.c)
target_include_directories(opennmsmodem_port_audio PUBLIC ${OPENNMSMODEM_DIR}/port/audio)
target_link_libraries(opennmsmodem_port_audio PUBLIC m)
