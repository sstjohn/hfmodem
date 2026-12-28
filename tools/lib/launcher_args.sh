# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

mail_word_count() {
  MAIL_WORD_COUNT=1
  MAIL_VALUE=0
  case "${1%%=*}" in
    --mail-receive|--mail-send|--mail-to|--mail-subject|--mail-sid|--mail-out|--mail-timeout|--mail-scan|--mail-password|--mail-password-file)
      MAIL_VALUE=1
      if [ "$1" = "${1%%=*}" ]; then
        [ "$#" -gt 1 ] || die "$1 needs a value"
        MAIL_WORD_COUNT=2
      fi ;;
  esac
}
