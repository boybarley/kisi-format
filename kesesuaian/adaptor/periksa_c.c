/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Boy Barley, Bihaba — Team Pasai Aceh
 * Conformance adapter: runs an existing C validator on one file.
 *   exit 0 = accepted, 1 = rejected (message on stderr).
 * Build against bihaba-creator, not yet released (minor 0):   cc -DPAKAI_KISI4 -Isrc periksa_c.c <bihaba sources> -lm
 * Build against the Qwen engine (minor 1):  cc -DPAKAI_KQ    -Isrc periksa_c.c <qwen sources>    -lm
 */
#include <stdio.h>
#include <stdint.h>
#include <stddef.h>
#ifdef PAKAI_KQ
#include "kisi_qwen35.h"
#else
#include "kisi4_format.h"
#endif

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "pakai: %s BERKAS\n", argv[0]); return 2; }
    char pesan[512] = {0};
#ifdef PAKAI_KQ
    int r = kq_periksa(argv[1], pesan, sizeof pesan);
#else
    uint64_t blok = 0;
    int r = kisi4_periksa(argv[1], &blok, pesan, sizeof pesan);
#endif
    if (r != 0) { fprintf(stderr, "DITOLAK (%d): %s\n", r, pesan); return 1; }
    return 0;
}
