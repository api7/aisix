#!/usr/bin/env python3
"""Fail-closed SPDX license compliance check for the AISIX gateway build graphs.

Evaluates active non-dev build graphs (using `cargo tree --locked -e normal,build
--no-dedupe` with release-equivalent `RUSTFLAGS`, scoped to shipped target
triples, augmented with cross-host Linux x86_64/aarch64 `[build-dependencies]`
resolution, and paired 1-to-1 with `cargo metadata --format-version 1 --locked`)
across all required production workspace roots:
1. Default Linux gateway build graph (`-p aisix-server --bin aisix`)
2. FIPS Linux gateway build graph (`-p aisix-server --bin aisix --features aisix-server/fips`
   with `RUSTFLAGS="--cfg aws_sdk_fips_only"`)
3. Browser PII WebAssembly module build graph (`-p aisix-pii-wasm` on `wasm32-unknown-unknown`)

Also verifies `LICENSE-aws-lc-fips` (exact SHA-256 and required sections) and
`NOTICE` (required OpenSSL, SSLeay, and complete `jitterentropy` copyright lines)
against locked crates.io `aws-lc-fips-sys 0.14.6`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Callable

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]

PERMITTED_LICENSES: frozenset[str] = frozenset(
    {
        "MIT",
        "Apache-2.0",
        "Apache-2.0 WITH LLVM-exception",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "ISC",
        "0BSD",
        "MIT-0",
        "Zlib",
        "Unicode-3.0",
        "Unicode-DFS-2016",
        "CDLA-Permissive-2.0",
        "BSL-1.0",
        "Unlicense",
        "CC0-1.0",
    }
)

# Complete official SPDX License List registry (spdx-license-ids 3.0.23,
# current + deprecated official short identifiers) used strictly for SPDX syntax
# validation across all `OR`/`AND` branches. Policy approval remains governed
# exclusively by `PERMITTED_LICENSES`.
KNOWN_SPDX_IDENTIFIERS: frozenset[str] = frozenset(
    {
        "0BSD",
        "3D-Slicer-1.0",
        "AAL",
        "ADSL",
        "AFL-1.1",
        "AFL-1.2",
        "AFL-2.0",
        "AFL-2.1",
        "AFL-3.0",
        "AGPL-1.0",
        "AGPL-1.0-only",
        "AGPL-1.0-or-later",
        "AGPL-3.0",
        "AGPL-3.0-only",
        "AGPL-3.0-or-later",
        "ALGLIB-Documentation",
        "AMD-newlib",
        "AMDPLPA",
        "AML",
        "AML-glslang",
        "AMPAS",
        "ANTLR-PD",
        "ANTLR-PD-fallback",
        "APAFML",
        "APL-1.0",
        "APSL-1.0",
        "APSL-1.1",
        "APSL-1.2",
        "APSL-2.0",
        "ASWF-Digital-Assets-1.0",
        "ASWF-Digital-Assets-1.1",
        "Abstyles",
        "AdaCore-doc",
        "Adobe-2006",
        "Adobe-Display-PostScript",
        "Adobe-Glyph",
        "Adobe-Utopia",
        "Advanced-Cryptics-Dictionary",
        "Afmparse",
        "Aladdin",
        "Apache-1.0",
        "Apache-1.1",
        "Apache-2.0",
        "App-s2p",
        "Arphic-1999",
        "Artistic-1.0",
        "Artistic-1.0-Perl",
        "Artistic-1.0-cl8",
        "Artistic-2.0",
        "Artistic-dist",
        "Aspell-RU",
        "BOLA-1.1",
        "BSD-1-Clause",
        "BSD-2-Clause",
        "BSD-2-Clause-Darwin",
        "BSD-2-Clause-FreeBSD",
        "BSD-2-Clause-NetBSD",
        "BSD-2-Clause-Patent",
        "BSD-2-Clause-Views",
        "BSD-2-Clause-first-lines",
        "BSD-2-Clause-pkgconf-disclaimer",
        "BSD-3-Clause",
        "BSD-3-Clause-Attribution",
        "BSD-3-Clause-Clear",
        "BSD-3-Clause-HP",
        "BSD-3-Clause-LBNL",
        "BSD-3-Clause-Modification",
        "BSD-3-Clause-No-Military-License",
        "BSD-3-Clause-No-Nuclear-License",
        "BSD-3-Clause-No-Nuclear-License-2014",
        "BSD-3-Clause-No-Nuclear-Warranty",
        "BSD-3-Clause-Open-MPI",
        "BSD-3-Clause-Sun",
        "BSD-3-Clause-Tso",
        "BSD-3-Clause-acpica",
        "BSD-3-Clause-flex",
        "BSD-4-Clause",
        "BSD-4-Clause-Shortened",
        "BSD-4-Clause-UC",
        "BSD-4.3RENO",
        "BSD-4.3TAHOE",
        "BSD-Advertising-Acknowledgement",
        "BSD-Attribution-HPND-disclaimer",
        "BSD-Inferno-Nettverk",
        "BSD-Mark-Modifications",
        "BSD-Protection",
        "BSD-Source-Code",
        "BSD-Source-beginning-file",
        "BSD-Systemics",
        "BSD-Systemics-W3Works",
        "BSL-1.0",
        "BUSL-1.1",
        "Baekmuk",
        "Bahyph",
        "Barr",
        "Beerware",
        "BitTorrent-1.0",
        "BitTorrent-1.1",
        "Bitstream-Charter",
        "Bitstream-Vera",
        "BlueOak-1.0.0",
        "Boehm-GC",
        "Boehm-GC-without-fee",
        "Borceux",
        "Brian-Gladman-2-Clause",
        "Brian-Gladman-3-Clause",
        "Buddy",
        "C-UDA-1.0",
        "CAL-1.0",
        "CAL-1.0-Combined-Work-Exception",
        "CAPEC-tou",
        "CATOSL-1.1",
        "CC-BY-1.0",
        "CC-BY-2.0",
        "CC-BY-2.5",
        "CC-BY-2.5-AU",
        "CC-BY-3.0",
        "CC-BY-3.0-AT",
        "CC-BY-3.0-AU",
        "CC-BY-3.0-DE",
        "CC-BY-3.0-IGO",
        "CC-BY-3.0-NL",
        "CC-BY-3.0-US",
        "CC-BY-4.0",
        "CC-BY-NC-1.0",
        "CC-BY-NC-2.0",
        "CC-BY-NC-2.5",
        "CC-BY-NC-3.0",
        "CC-BY-NC-3.0-DE",
        "CC-BY-NC-4.0",
        "CC-BY-NC-ND-1.0",
        "CC-BY-NC-ND-2.0",
        "CC-BY-NC-ND-2.5",
        "CC-BY-NC-ND-3.0",
        "CC-BY-NC-ND-3.0-DE",
        "CC-BY-NC-ND-3.0-IGO",
        "CC-BY-NC-ND-4.0",
        "CC-BY-NC-SA-1.0",
        "CC-BY-NC-SA-2.0",
        "CC-BY-NC-SA-2.0-DE",
        "CC-BY-NC-SA-2.0-FR",
        "CC-BY-NC-SA-2.0-UK",
        "CC-BY-NC-SA-2.5",
        "CC-BY-NC-SA-3.0",
        "CC-BY-NC-SA-3.0-DE",
        "CC-BY-NC-SA-3.0-IGO",
        "CC-BY-NC-SA-4.0",
        "CC-BY-ND-1.0",
        "CC-BY-ND-2.0",
        "CC-BY-ND-2.5",
        "CC-BY-ND-3.0",
        "CC-BY-ND-3.0-DE",
        "CC-BY-ND-4.0",
        "CC-BY-SA-1.0",
        "CC-BY-SA-2.0",
        "CC-BY-SA-2.0-UK",
        "CC-BY-SA-2.1-JP",
        "CC-BY-SA-2.5",
        "CC-BY-SA-3.0",
        "CC-BY-SA-3.0-AT",
        "CC-BY-SA-3.0-DE",
        "CC-BY-SA-3.0-IGO",
        "CC-BY-SA-4.0",
        "CC-PDDC",
        "CC-PDM-1.0",
        "CC-SA-1.0",
        "CC0-1.0",
        "CDDL-1.0",
        "CDDL-1.1",
        "CDL-1.0",
        "CDLA-Permissive-1.0",
        "CDLA-Permissive-2.0",
        "CDLA-Sharing-1.0",
        "CECILL-1.0",
        "CECILL-1.1",
        "CECILL-2.0",
        "CECILL-2.1",
        "CECILL-B",
        "CECILL-C",
        "CERN-OHL-1.1",
        "CERN-OHL-1.2",
        "CERN-OHL-P-2.0",
        "CERN-OHL-S-2.0",
        "CERN-OHL-W-2.0",
        "CFITSIO",
        "CMU-Mach",
        "CMU-Mach-nodoc",
        "CNRI-Jython",
        "CNRI-Python",
        "CNRI-Python-GPL-Compatible",
        "COIL-1.0",
        "CPAL-1.0",
        "CPL-1.0",
        "CPOL-1.02",
        "CUA-OPL-1.0",
        "Caldera",
        "Caldera-no-preamble",
        "Catharon",
        "ClArtistic",
        "Clips",
        "Community-Spec-1.0",
        "Condor-1.1",
        "Cornell-Lossless-JPEG",
        "Cronyx",
        "Crossword",
        "CryptoSwift",
        "CrystalStacker",
        "Cube",
        "D-FSL-1.0",
        "DEC-3-Clause",
        "DL-DE-BY-2.0",
        "DL-DE-ZERO-2.0",
        "DOC",
        "DRL-1.0",
        "DRL-1.1",
        "DSDP",
        "DocBook-DTD",
        "DocBook-Schema",
        "DocBook-Stylesheet",
        "DocBook-XML",
        "Dotseqn",
        "ECL-1.0",
        "ECL-2.0",
        "EFL-1.0",
        "EFL-2.0",
        "EPICS",
        "EPL-1.0",
        "EPL-2.0",
        "ESA-PL-permissive-2.4",
        "ESA-PL-strong-copyleft-2.4",
        "ESA-PL-weak-copyleft-2.4",
        "EUDatagrid",
        "EUPL-1.0",
        "EUPL-1.1",
        "EUPL-1.2",
        "Elastic-2.0",
        "Entessa",
        "ErlPL-1.1",
        "Eurosym",
        "FBM",
        "FDK-AAC",
        "FSFAP",
        "FSFAP-no-warranty-disclaimer",
        "FSFUL",
        "FSFULLR",
        "FSFULLRSD",
        "FSFULLRWD",
        "FSL-1.1-ALv2",
        "FSL-1.1-MIT",
        "FTL",
        "Fair",
        "Ferguson-Twofish",
        "Frameworx-1.0",
        "FreeBSD-DOC",
        "FreeImage",
        "Furuseth",
        "GCR-docs",
        "GD",
        "GFDL-1.1",
        "GFDL-1.1-invariants-only",
        "GFDL-1.1-invariants-or-later",
        "GFDL-1.1-no-invariants-only",
        "GFDL-1.1-no-invariants-or-later",
        "GFDL-1.1-only",
        "GFDL-1.1-or-later",
        "GFDL-1.2",
        "GFDL-1.2-invariants-only",
        "GFDL-1.2-invariants-or-later",
        "GFDL-1.2-no-invariants-only",
        "GFDL-1.2-no-invariants-or-later",
        "GFDL-1.2-only",
        "GFDL-1.2-or-later",
        "GFDL-1.3",
        "GFDL-1.3-invariants-only",
        "GFDL-1.3-invariants-or-later",
        "GFDL-1.3-no-invariants-only",
        "GFDL-1.3-no-invariants-or-later",
        "GFDL-1.3-only",
        "GFDL-1.3-or-later",
        "GL2PS",
        "GLWTPL",
        "GPL-1.0",
        "GPL-1.0-only",
        "GPL-1.0-or-later",
        "GPL-2.0",
        "GPL-2.0-only",
        "GPL-2.0-or-later",
        "GPL-2.0-with-GCC-exception",
        "GPL-2.0-with-autoconf-exception",
        "GPL-2.0-with-bison-exception",
        "GPL-2.0-with-classpath-exception",
        "GPL-2.0-with-font-exception",
        "GPL-3.0",
        "GPL-3.0-only",
        "GPL-3.0-or-later",
        "GPL-3.0-with-GCC-exception",
        "GPL-3.0-with-autoconf-exception",
        "Game-Programming-Gems",
        "Giftware",
        "Glide",
        "Glulxe",
        "Graphics-Gems",
        "Gutmann",
        "HDF5",
        "HIDAPI",
        "HP-1986",
        "HP-1989",
        "HPND",
        "HPND-DEC",
        "HPND-Fenneberg-Livingston",
        "HPND-INRIA-IMAG",
        "HPND-Intel",
        "HPND-Kevlin-Henney",
        "HPND-MIT-disclaimer",
        "HPND-Markus-Kuhn",
        "HPND-Netrek",
        "HPND-Pbmplus",
        "HPND-SMC",
        "HPND-UC",
        "HPND-UC-export-US",
        "HPND-doc",
        "HPND-doc-sell",
        "HPND-export-US",
        "HPND-export-US-acknowledgement",
        "HPND-export-US-modify",
        "HPND-export2-US",
        "HPND-merchantability-variant",
        "HPND-sell-MIT-disclaimer-xserver",
        "HPND-sell-regexpr",
        "HPND-sell-variant",
        "HPND-sell-variant-MIT-disclaimer",
        "HPND-sell-variant-MIT-disclaimer-rev",
        "HPND-sell-variant-critical-systems",
        "HTMLTIDY",
        "HaskellReport",
        "Hippocratic-2.1",
        "IBM-pibs",
        "ICU",
        "IEC-Code-Components-EULA",
        "IJG",
        "IJG-short",
        "IPA",
        "IPL-1.0",
        "ISC",
        "ISC-Veillard",
        "ISO-permission",
        "ImageMagick",
        "Imlib2",
        "Info-ZIP",
        "Inner-Net-2.0",
        "InnoSetup",
        "Intel",
        "Intel-ACPI",
        "Interbase-1.0",
        "JPL-image",
        "JPNIC",
        "JSON",
        "Jam",
        "JasPer-2.0",
        "Kastrup",
        "Kazlib",
        "Knuth-CTAN",
        "LAL-1.2",
        "LAL-1.3",
        "LGPL-2.0",
        "LGPL-2.0-only",
        "LGPL-2.0-or-later",
        "LGPL-2.1",
        "LGPL-2.1-only",
        "LGPL-2.1-or-later",
        "LGPL-3.0",
        "LGPL-3.0-only",
        "LGPL-3.0-or-later",
        "LGPLLR",
        "LOOP",
        "LPD-document",
        "LPL-1.0",
        "LPL-1.02",
        "LPPL-1.0",
        "LPPL-1.1",
        "LPPL-1.2",
        "LPPL-1.3a",
        "LPPL-1.3c",
        "LZMA-SDK-9.11-to-9.20",
        "LZMA-SDK-9.22",
        "Latex2e",
        "Latex2e-translated-notice",
        "Leptonica",
        "LiLiQ-P-1.1",
        "LiLiQ-R-1.1",
        "LiLiQ-Rplus-1.1",
        "Libpng",
        "Linux-OpenIB",
        "Linux-man-pages-1-para",
        "Linux-man-pages-copyleft",
        "Linux-man-pages-copyleft-2-para",
        "Linux-man-pages-copyleft-var",
        "Lucida-Bitmap-Fonts",
        "MIPS",
        "MIT",
        "MIT-0",
        "MIT-CMU",
        "MIT-Click",
        "MIT-Festival",
        "MIT-Khronos-old",
        "MIT-Modern-Variant",
        "MIT-STK",
        "MIT-Wu",
        "MIT-advertising",
        "MIT-enna",
        "MIT-feh",
        "MIT-open-group",
        "MIT-testregex",
        "MITNFA",
        "MMIXware",
        "MMPL-1.0.1",
        "MPEG-SSG",
        "MPL-1.0",
        "MPL-1.1",
        "MPL-2.0",
        "MPL-2.0-no-copyleft-exception",
        "MS-LPL",
        "MS-PL",
        "MS-RL",
        "MTLL",
        "Mackerras-3-Clause",
        "Mackerras-3-Clause-acknowledgment",
        "MakeIndex",
        "Martin-Birgmeier",
        "McPhee-slideshow",
        "Minpack",
        "MirOS",
        "Motosoto",
        "MulanPSL-1.0",
        "MulanPSL-2.0",
        "Multics",
        "Mup",
        "NAIST-2003",
        "NASA-1.3",
        "NBPL-1.0",
        "NCBI-PD",
        "NCGL-UK-2.0",
        "NCL",
        "NCSA",
        "NGPL",
        "NICTA-1.0",
        "NIST-PD",
        "NIST-PD-TNT",
        "NIST-PD-fallback",
        "NIST-Software",
        "NLOD-1.0",
        "NLOD-2.0",
        "NLPL",
        "NOSL",
        "NPL-1.0",
        "NPL-1.1",
        "NPOSL-3.0",
        "NRL",
        "NTIA-PD",
        "NTP",
        "NTP-0",
        "Naumen",
        "Net-SNMP",
        "NetCDF",
        "Newsletr",
        "Nokia",
        "Noweb",
        "Nunit",
        "O-UDA-1.0",
        "OAR",
        "OCCT-PL",
        "OCLC-2.0",
        "ODC-By-1.0",
        "ODbL-1.0",
        "OFFIS",
        "OFL-1.0",
        "OFL-1.0-RFN",
        "OFL-1.0-no-RFN",
        "OFL-1.1",
        "OFL-1.1-RFN",
        "OFL-1.1-no-RFN",
        "OGC-1.0",
        "OGDL-Taiwan-1.0",
        "OGL-Canada-2.0",
        "OGL-UK-1.0",
        "OGL-UK-2.0",
        "OGL-UK-3.0",
        "OGTSL",
        "OLDAP-1.1",
        "OLDAP-1.2",
        "OLDAP-1.3",
        "OLDAP-1.4",
        "OLDAP-2.0",
        "OLDAP-2.0.1",
        "OLDAP-2.1",
        "OLDAP-2.2",
        "OLDAP-2.2.1",
        "OLDAP-2.2.2",
        "OLDAP-2.3",
        "OLDAP-2.4",
        "OLDAP-2.5",
        "OLDAP-2.6",
        "OLDAP-2.7",
        "OLDAP-2.8",
        "OLFL-1.3",
        "OML",
        "OPL-1.0",
        "OPL-UK-3.0",
        "OPUBL-1.0",
        "OSC-1.0",
        "OSET-PL-2.1",
        "OSL-1.0",
        "OSL-1.1",
        "OSL-2.0",
        "OSL-2.1",
        "OSL-3.0",
        "OSSP",
        "OpenMDW-1.0",
        "OpenPBS-2.3",
        "OpenSSL",
        "OpenSSL-standalone",
        "OpenVision",
        "PADL",
        "PDDL-1.0",
        "PHP-3.0",
        "PHP-3.01",
        "PPL",
        "PSF-2.0",
        "ParaType-Free-Font-1.3",
        "Parity-6.0.0",
        "Parity-7.0.0",
        "Pixar",
        "Plexus",
        "PolyForm-Noncommercial-1.0.0",
        "PolyForm-Small-Business-1.0.0",
        "PostgreSQL",
        "Python-2.0",
        "Python-2.0.1",
        "QPL-1.0",
        "QPL-1.0-INRIA-2004",
        "Qhull",
        "RHeCos-1.1",
        "RPL-1.1",
        "RPL-1.5",
        "RPSL-1.0",
        "RSA-MD",
        "RSCPL",
        "Rdisc",
        "Ruby",
        "Ruby-pty",
        "SAX-PD",
        "SAX-PD-2.0",
        "SCEA",
        "SGI-B-1.0",
        "SGI-B-1.1",
        "SGI-B-2.0",
        "SGI-OpenGL",
        "SGMLUG-PM",
        "SGP4",
        "SHL-0.5",
        "SHL-0.51",
        "SISSL",
        "SISSL-1.2",
        "SL",
        "SMAIL-GPL",
        "SMLNJ",
        "SMPPL",
        "SNIA",
        "SOFA",
        "SPL-1.0",
        "SSH-OpenSSH",
        "SSH-short",
        "SSLeay-standalone",
        "SSPL-1.0",
        "SUL-1.0",
        "SWL",
        "Saxpath",
        "SchemeReport",
        "Sendmail",
        "Sendmail-8.23",
        "Sendmail-Open-Source-1.1",
        "SimPL-2.0",
        "Sleepycat",
        "Soundex",
        "Spencer-86",
        "Spencer-94",
        "Spencer-99",
        "StandardML-NJ",
        "SugarCRM-1.1.3",
        "Sun-PPP",
        "Sun-PPP-2000",
        "SunPro",
        "Symlinks",
        "TAPR-OHL-1.0",
        "TCL",
        "TCP-wrappers",
        "TGPPL-1.0",
        "TMate",
        "TORQUE-1.1",
        "TOSL",
        "TPDL",
        "TPL-1.0",
        "TTWL",
        "TTYP0",
        "TU-Berlin-1.0",
        "TU-Berlin-2.0",
        "TekHVC",
        "TermReadKey",
        "ThirdEye",
        "TrustedQSL",
        "UCAR",
        "UCL-1.0",
        "UMich-Merit",
        "UPL-1.0",
        "URT-RLE",
        "Ubuntu-font-1.0",
        "UnRAR",
        "Unicode-3.0",
        "Unicode-DFS-2015",
        "Unicode-DFS-2016",
        "Unicode-TOU",
        "UnixCrypt",
        "Unlicense",
        "Unlicense-libtelnet",
        "Unlicense-libwhirlpool",
        "VOSTROM",
        "VSL-1.0",
        "Vim",
        "Vixie-Cron",
        "W3C",
        "W3C-19980720",
        "W3C-20150513",
        "WTFNMFPL",
        "WTFPL",
        "Watcom-1.0",
        "Widget-Workshop",
        "WordNet",
        "Wsuipa",
        "X11",
        "X11-distribute-modifications-variant",
        "X11-no-permit-persons",
        "X11-swapped",
        "XFree86-1.1",
        "XSkat",
        "Xdebug-1.03",
        "Xerox",
        "Xfig",
        "Xnet",
        "YPL-1.0",
        "YPL-1.1",
        "ZPL-1.1",
        "ZPL-2.0",
        "ZPL-2.1",
        "Zed",
        "Zeeff",
        "Zend-2.0",
        "Zimbra-1.3",
        "Zimbra-1.4",
        "Zlib",
        "any-OSI",
        "any-OSI-perl-modules",
        "bcrypt-Solar-Designer",
        "blessing",
        "bzip2-1.0.5",
        "bzip2-1.0.6",
        "check-cvs",
        "checkmk",
        "copyleft-next-0.3.0",
        "copyleft-next-0.3.1",
        "curl",
        "cve-tou",
        "diffmark",
        "dtoa",
        "dvipdfm",
        "eCos-2.0",
        "eGenix",
        "etalab-2.0",
        "fwlw",
        "gSOAP-1.3b",
        "generic-xts",
        "gnuplot",
        "gtkbook",
        "hdparm",
        "hyphen-bulgarian",
        "iMatix",
        "jove",
        "libpng-1.6.35",
        "libpng-2.0",
        "libselinux-1.0",
        "libtiff",
        "libutil-David-Nugent",
        "lsof",
        "magaz",
        "mailprio",
        "man2html",
        "metamail",
        "mpi-permissive",
        "mpich2",
        "mplus",
        "ngrep",
        "pkgconf",
        "pnmstitch",
        "psfrag",
        "psutils",
        "python-ldap",
        "radvd",
        "snprintf",
        "softSurfer",
        "ssh-keyscan",
        "swrule",
        "threeparttable",
        "ulem",
        "w3m",
        "wwl",
        "wxWindows",
        "xinetd",
        "xkeyboard-config-Zinoviev",
        "xlock",
        "xpp",
        "xzoom",
        "zlib-acknowledgement",
    }
)

# Complete official SPDX License Exceptions registry (spdx-exceptions 2.5.0,
# current + deprecated official exception identifiers).
KNOWN_SPDX_EXCEPTIONS: frozenset[str] = frozenset(
    {
        "389-exception",
        "Asterisk-exception",
        "Autoconf-exception-2.0",
        "Autoconf-exception-3.0",
        "Autoconf-exception-generic",
        "Autoconf-exception-generic-3.0",
        "Autoconf-exception-macro",
        "Bison-exception-1.24",
        "Bison-exception-2.2",
        "Bootloader-exception",
        "CLISP-exception-2.0",
        "Classpath-exception-2.0",
        "DigiRule-FOSS-exception",
        "FLTK-exception",
        "Fawkes-Runtime-exception",
        "Font-exception-2.0",
        "GCC-exception-2.0",
        "GCC-exception-2.0-note",
        "GCC-exception-3.1",
        "GNAT-exception",
        "GNOME-examples-exception",
        "GNU-compiler-exception",
        "GPL-3.0-interface-exception",
        "GPL-3.0-linking-exception",
        "GPL-3.0-linking-source-exception",
        "GPL-CC-1.0",
        "GStreamer-exception-2005",
        "GStreamer-exception-2008",
        "Gmsh-exception",
        "KiCad-libraries-exception",
        "LGPL-3.0-linking-exception",
        "LLGPL",
        "LLVM-exception",
        "LZMA-exception",
        "Libtool-exception",
        "Linux-syscall-note",
        "Nokia-Qt-exception-1.1",
        "OCCT-exception-1.0",
        "OCaml-LGPL-linking-exception",
        "OpenJDK-assembly-exception-1.0",
        "PS-or-PDF-font-exception-20170817",
        "QPL-1.0-INRIA-2004-exception",
        "Qt-GPL-exception-1.0",
        "Qt-LGPL-exception-1.1",
        "Qwt-exception-1.0",
        "SANE-exception",
        "SHL-2.0",
        "SHL-2.1",
        "SWI-exception",
        "Swift-exception",
        "Texinfo-exception",
        "UBDL-exception",
        "Universal-FOSS-exception-1.0",
        "WxWindows-exception-3.1",
        "cryptsetup-OpenSSL-exception",
        "eCos-exception-2.0",
        "fmt-exception",
        "freertos-exception-2.0",
        "gnu-javamail-exception",
        "i2p-gpl-java-exception",
        "libpri-OpenH323-exception",
        "mif-exception",
        "openvpn-openssl-exception",
        "stunnel-exception",
        "u-boot-exception-2.0",
        "vsftpd-openssl-exception",
        "x11vnc-openssl-exception",
    }
)

REQUIRED_PRODUCTION_WORKSPACE_MEMBERS: tuple[str, ...] = (
    "aisix-server",
    "aisix-pii-wasm",
)

SHIPPED_LINUX_TARGETS: tuple[str, ...] = (
    "x86_64-unknown-linux-gnu",
    "aarch64-unknown-linux-gnu",
)
SHIPPED_WASM_TARGETS: tuple[str, ...] = ("wasm32-unknown-unknown",)
FIPS_RELEASE_RUSTFLAGS = "--cfg aws_sdk_fips_only"

CRATES_IO_SOURCE = "registry+https://github.com/rust-lang/crates.io-index"
FIPS_OPENSSL_PACKAGE = "aws-lc-fips-sys"
EXPECTED_AWS_LC_FIPS_SYS_VERSION = "0.14.6"
EXPECTED_AWS_LC_FIPS_SYS_SOURCE = CRATES_IO_SOURCE
EXPECTED_AWS_LC_FIPS_SYS_CHECKSUM = (
    "708c33c9f830c40f2960065e1aaf8ffb6876b9a1fbf1d16fbbeb6be6aa9dcbfd"
)
AWS_LC_FIPS_LICENSE_FILENAME = "LICENSE-aws-lc-fips"
EXPECTED_AWS_LC_FIPS_LICENSE_SHA256 = (
    "5df09a98cac8843239a4d8f48a85089de6b68ed106612afcd2aa37a6453c2e3f"
)
REQUIRED_AWS_LC_FIPS_SECTIONS: tuple[str, ...] = (
    "OpenSSL License",
    "This product includes software developed by the OpenSSL Project",
    "Original SSLeay License",
    "This product includes cryptographic software written by Eric Young",
    "ISC license",
    "third_party/fiat carries the MIT license",
    "third_party/jitterentropy is distributed under the 3-Clause BSD",
    "Apache 2.0 license",
)

NOTICE_FILENAME = "NOTICE"
REQUIRED_NOTICE_LINES: tuple[str, ...] = (
    "This product includes software developed by the OpenSSL Project for use in the OpenSSL Toolkit (http://www.openssl.org/)",
    "This product includes cryptographic software written by Eric Young (eay@cryptsoft.com)",
    "Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.",
    "Copyright Stephan Mueller <smueller@chronox.de>, 2013 - 2025",
    "Copyright Stephan Mueller <smueller@chronox.de>, 2014 - 2025",
    "Copyright (C) 2017 - 2021, Stephan Mueller <smueller@chronox.de>",
    "Copyright (C) 2021 - 2025, Joshua E. Hill <josh@keypair.us>",
    "Copyright (C) 2021 - 2025, Stephan Mueller <smueller@chronox.de>",
)

UNASSERTED_TOKENS: frozenset[str] = frozenset(
    {"NOASSERTION", "NONE", "UNKNOWN", "UNLICENSED"}
)

_IDENT_TOKEN_RE = re.compile(r"[A-Za-z0-9.\-]+\+?")
_LICENSE_REF_RE = re.compile(
    r"^(?:DocumentRef-[A-Za-z0-9.\-]+:)?LicenseRef-[A-Za-z0-9.\-]+$"
)
_LOCK_KV_RE = re.compile(r'^([A-Za-z0-9_\-]+)\s*=\s*"([^"]*)"\s*$')
_CFG_TOKEN_RE = re.compile(r'\s*(\(|\)|,|=|"[^"]*"|[A-Za-z0-9_\-]+)\s*')


class LicenseParseError(ValueError):
    """Raised when an SPDX license expression is empty, unasserted, or invalid."""


def tokenize_spdx(expr: str) -> list[str]:
    """Tokenize an SPDX expression while enforcing Annex D.1 word-token boundaries."""
    if not expr or not expr.strip():
        raise LicenseParseError("empty license expression")
    tokens: list[str] = []
    pos = 0
    length = len(expr)
    while pos < length:
        ch = expr[pos]
        if ch.isspace():
            pos += 1
            continue
        if ch in ("(", ")", "/"):
            tokens.append(ch)
            pos += 1
            continue
        match = _IDENT_TOKEN_RE.match(expr, pos)
        if not match:
            raise LicenseParseError(
                f"unexpected character at offset {pos} in {expr!r}"
            )
        tok = match.group(0)
        if tok in ("AND+", "OR+", "WITH+"):
            raise LicenseParseError(f"invalid operator token {tok!r} in {expr!r}")
        next_pos = match.end()
        if next_pos < length:
            next_ch = expr[next_pos]
            if not next_ch.isspace() and next_ch not in ("(", ")", "/"):
                raise LicenseParseError(
                    f"missing whitespace or delimiter after {tok!r} at offset {next_pos} in {expr!r}"
                )
        tokens.append(tok)
        pos = next_pos
    if not tokens:
        raise LicenseParseError("empty license expression")
    return tokens


class _Parser:
    def __init__(self, tokens: list[str], allow_atom: Callable[[str], bool]) -> None:
        self._tokens = tokens
        self._pos = 0
        self._allow_atom = allow_atom

    def _peek(self) -> str | None:
        if self._pos < len(self._tokens):
            return self._tokens[self._pos]
        return None

    def _next(self) -> str:
        tok = self._peek()
        if tok is None:
            raise LicenseParseError("unexpected end of license expression")
        self._pos += 1
        return tok

    def parse(self) -> bool:
        result = self._parse_or()
        if self._peek() is not None:
            raise LicenseParseError(f"unexpected trailing token {self._peek()!r}")
        return result

    def _parse_or(self) -> bool:
        results = [self._parse_and()]
        while self._peek() in ("OR", "/"):
            self._next()
            results.append(self._parse_and())
        return any(results)

    def _parse_and(self) -> bool:
        results = [self._parse_atom()]
        while self._peek() == "AND":
            self._next()
            results.append(self._parse_atom())
        return all(results)

    def _parse_atom(self) -> bool:
        tok = self._next()
        if tok == "(":
            val = self._parse_or()
            if self._peek() != ")":
                raise LicenseParseError("missing closing parenthesis ')'")
            self._next()
            if self._peek() == "WITH":
                raise LicenseParseError("'WITH' cannot apply to a parenthesized expression")
            return val
        if tok in (")", "AND", "OR", "/", "WITH"):
            raise LicenseParseError(f"unexpected operator or delimiter {tok!r}")
        base_id = tok.rstrip("+")
        if not base_id or base_id.upper() in UNASSERTED_TOKENS:
            raise LicenseParseError(f"unasserted license token {tok!r}")
        if base_id not in KNOWN_SPDX_IDENTIFIERS and not _LICENSE_REF_RE.match(base_id):
            raise LicenseParseError(f"unknown SPDX license identifier {tok!r}")
        atom = tok
        if self._peek() == "WITH":
            self._next()
            exc = self._next()
            if exc in ("(", ")", "AND", "OR", "/", "WITH"):
                raise LicenseParseError(f"invalid exception identifier {exc!r} after 'WITH'")
            exc_base = exc.rstrip("+")
            if not exc_base or exc_base.upper() in UNASSERTED_TOKENS:
                raise LicenseParseError(f"unasserted exception token {exc!r}")
            if exc not in KNOWN_SPDX_EXCEPTIONS:
                raise LicenseParseError(
                    f"unknown SPDX exception identifier {exc!r} after 'WITH'"
                )
            atom = f"{atom} WITH {exc}"
        return self._allow_atom(atom)


def is_license_permitted(
    package_name: str,
    license_expr: str | None,
    *,
    fips_graph: bool = False,
    package_version: str | None = None,
    package_source: str | None = None,
) -> tuple[bool, str]:
    """Evaluate whether `license_expr` is permitted for `package_name`."""
    if license_expr is None or not license_expr.strip():
        return False, "missing license metadata"
    stripped = license_expr.strip()
    if stripped.rstrip("+").upper() in UNASSERTED_TOKENS:
        return False, f"unasserted license {stripped!r}"

    def allow_atom(atom: str) -> bool:
        if atom in PERMITTED_LICENSES:
            return True
        if (
            atom == "OpenSSL"
            and fips_graph
            and package_name == FIPS_OPENSSL_PACKAGE
            and package_version == EXPECTED_AWS_LC_FIPS_SYS_VERSION
            and package_source == EXPECTED_AWS_LC_FIPS_SYS_SOURCE
        ):
            return True
        return False

    try:
        tokens = tokenize_spdx(stripped)
        allowed = _Parser(tokens, allow_atom).parse()
    except LicenseParseError as exc:
        return False, f"invalid SPDX expression {stripped!r}: {exc}"

    if not allowed:
        return False, f"disallowed license expression {stripped!r}"
    return True, "ok"


def build_cargo_env(*, fips_graph: bool) -> dict[str, str]:
    """Construct a clean Cargo subprocess environment matching `build-image-binary.sh`."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("CARGO_BUILD_RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS")
        and not (k.startswith("CARGO_TARGET_") and k.endswith("_RUSTFLAGS"))
    }
    env["RUSTFLAGS"] = FIPS_RELEASE_RUSTFLAGS if fips_graph else ""
    return env


def run_cargo_metadata(
    repo_root: Path,
    extra_args: list[str],
    *,
    fips_graph: bool = False,
) -> dict:
    cmd = ["cargo", "metadata", "--format-version", "1", "--locked", *extra_args]
    proc = subprocess.run(
        cmd,
        cwd=repo_root,
        env=build_cargo_env(fips_graph=fips_graph),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        stderr = proc.stderr.strip() or "<empty stderr>"
        raise RuntimeError(
            f"cargo metadata failed (exit {proc.returncode}) in {repo_root} "
            f"for command {' '.join(cmd)!r}: {stderr}"
        )
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"cargo metadata produced malformed JSON in {repo_root} "
            f"for command {' '.join(cmd)!r}: {exc}"
        ) from exc
    if not isinstance(data, dict):
        raise RuntimeError("cargo metadata root JSON value must be an object")
    return data


def run_cargo_tree_active_lines(
    repo_root: Path,
    root_name: str,
    extra_args: list[str],
    *,
    targets: tuple[str, ...] = SHIPPED_LINUX_TARGETS,
    fips_graph: bool = False,
) -> set[str]:
    """Resolve active non-dev package identities via `cargo tree -e normal,build`."""
    target_args: list[str] = []
    if targets:
        for triple in targets:
            target_args.extend(["--target", triple])
    else:
        target_args.extend(["--target", "all"])

    cmd = [
        "cargo",
        "tree",
        "--locked",
        "-e",
        "normal,build",
        "--no-dedupe",
        *target_args,
        "--prefix",
        "none",
        "--format",
        "{p}",
        "-p",
        root_name,
        *extra_args,
    ]
    proc = subprocess.run(
        cmd,
        cwd=repo_root,
        env=build_cargo_env(fips_graph=fips_graph),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        stderr = proc.stderr.strip() or "<empty stderr>"
        raise RuntimeError(
            f"cargo tree failed (exit {proc.returncode}) in {repo_root} "
            f"for command {' '.join(cmd)!r}: {stderr}"
        )

    lines = {raw.strip() for raw in proc.stdout.splitlines() if raw.strip()}
    if not lines:
        raise RuntimeError(f"cargo tree returned zero packages for {root_name!r}")
    return lines


def pkg_matches_cargo_tree_line(pkg: dict, raw_line: str) -> bool:
    """Check whether `cargo tree --format '{p}'` line `raw_line` identifies `pkg`."""
    candidates_to_test = [raw_line]
    if raw_line.endswith(" (*)"):
        candidates_to_test.append(raw_line[:-4])

    is_proc_macro = any(
        "proc-macro" in (t.get("kind") or []) for t in (pkg.get("targets") or [])
    )
    pm_suffixes = (" (proc-macro)", "") if is_proc_macro else ("",)
    prefix = f"{pkg['name']} v{pkg['version']}"
    src = pkg.get("source")

    for cand in candidates_to_test:
        for pm_suffix in pm_suffixes:
            if src is None:
                manifest_path = Path(pkg["manifest_path"])
                raw_dir = str(manifest_path.parent)
                resolved_dir = str(manifest_path.resolve().parent)
                if cand in (
                    f"{prefix} ({raw_dir}){pm_suffix}",
                    f"{prefix} ({resolved_dir}){pm_suffix}",
                ):
                    return True
            elif src == CRATES_IO_SOURCE:
                if cand == f"{prefix}{pm_suffix}":
                    return True
            elif isinstance(src, str) and src.startswith("git+"):
                git_spec = src[len("git+") :]
                if "#" in git_spec:
                    git_url, full_sha = git_spec.rsplit("#", 1)
                    head = f"{prefix} ({git_url}#"
                    tail = f"){pm_suffix}"
                    if cand.startswith(head) and cand.endswith(tail):
                        sha_frag = cand[len(head) : len(cand) - len(tail)]
                        if len(sha_frag) >= 7 and full_sha.startswith(sha_frag):
                            return True
                else:
                    if cand == f"{prefix} ({git_spec}){pm_suffix}":
                        return True
            elif isinstance(src, str) and src.startswith("registry+"):
                reg_url = src[len("registry+") :]
                if cand in (
                    f"{prefix} ({reg_url}){pm_suffix}",
                    f"{prefix} (registry {reg_url}){pm_suffix}",
                ):
                    return True
    return False


def resolve_tree_lines_to_packages(
    active_tree_lines: set[str],
    all_packages: list[dict],
) -> list[dict]:
    """Map each `cargo tree` package line 1-to-1 onto a `cargo metadata` package."""
    selected_by_id: dict[str, dict] = {}
    for line in sorted(active_tree_lines):
        matches = [pkg for pkg in all_packages if pkg_matches_cargo_tree_line(pkg, line)]
        if len(matches) == 0:
            raise RuntimeError(
                f"unresolved cargo tree package line {line!r}: matched 0 packages in cargo metadata"
            )
        if len(matches) > 1:
            matched_ids = [m["id"] for m in matches]
            raise RuntimeError(
                f"ambiguous cargo tree package line {line!r}: matched {len(matches)} packages in cargo metadata ({matched_ids})"
            )
        pkg = matches[0]
        selected_by_id[pkg["id"]] = pkg
    return [selected_by_id[pid] for pid in sorted(selected_by_id)]


def _eval_cfg_expr_for_host(
    expr: str,
    flags: frozenset[str],
    kv_props: dict[str, frozenset[str]],
) -> bool:
    tokens: list[str] = []
    pos = 0
    while pos < len(expr):
        m = _CFG_TOKEN_RE.match(expr, pos)
        if not m:
            return True
        tokens.append(m.group(1))
        pos = m.end()

    idx = 0

    def peek() -> str | None:
        return tokens[idx] if idx < len(tokens) else None

    def next_tok() -> str:
        nonlocal idx
        t = tokens[idx]
        idx += 1
        return t

    def parse_node() -> bool:
        t = next_tok()
        if t in ("all", "any") and peek() == "(":
            next_tok()
            items: list[bool] = []
            while peek() is not None and peek() != ")":
                items.append(parse_node())
                if peek() == ",":
                    next_tok()
            if peek() == ")":
                next_tok()
            return all(items) if t == "all" else any(items)
        if t == "not" and peek() == "(":
            next_tok()
            inner = parse_node()
            if peek() == ")":
                next_tok()
            return not inner
        if peek() == "=":
            next_tok()
            val_tok = next_tok()
            val = (
                val_tok[1:-1]
                if val_tok.startswith('"') and val_tok.endswith('"')
                else val_tok
            )
            if t in kv_props:
                return val in kv_props[t]
            return False
        return t in flags

    try:
        return parse_node()
    except Exception:
        return True


def target_matches_shipped_linux_host(
    target_spec: str | None,
    *,
    fips_graph: bool = False,
) -> bool:
    """Return True if a Cargo dependency `target` predicate applies on either
    `x86_64-unknown-linux-gnu` or `aarch64-unknown-linux-gnu` native build hosts.
    """
    if target_spec is None:
        return True
    stripped = target_spec.strip()
    if not stripped.startswith("cfg(") or not stripped.endswith(")"):
        return stripped in SHIPPED_LINUX_TARGETS

    inner = stripped[4:-1].strip()
    extra_flags = ("aws_sdk_fips_only",) if fips_graph else ()
    linux_hosts = (
        (
            frozenset(("unix", *extra_flags)),
            {
                "target_arch": frozenset(("x86_64",)),
                "target_os": frozenset(("linux",)),
                "target_family": frozenset(("unix",)),
                "target_env": frozenset(("gnu",)),
                "target_endian": frozenset(("little",)),
                "target_pointer_width": frozenset(("64",)),
                "target_vendor": frozenset(("unknown",)),
                "target_abi": frozenset(("",)),
                "target_feature": frozenset(("fxsr", "sse", "sse2")),
            },
        ),
        (
            frozenset(("unix", *extra_flags)),
            {
                "target_arch": frozenset(("aarch64",)),
                "target_os": frozenset(("linux",)),
                "target_family": frozenset(("unix",)),
                "target_env": frozenset(("gnu",)),
                "target_endian": frozenset(("little",)),
                "target_pointer_width": frozenset(("64",)),
                "target_vendor": frozenset(("unknown",)),
                "target_abi": frozenset(("",)),
                "target_feature": frozenset(("neon",)),
            },
        ),
    )
    return any(
        _eval_cfg_expr_for_host(inner, flags, kv_props)
        for flags, kv_props in linux_hosts
    )


def augment_with_linux_host_build_dependencies(
    visited_pkgs: list[dict],
    metadata: dict,
    *,
    fips_graph: bool = False,
) -> list[dict]:
    """Include `[build-dependencies]` and build-helper dependencies active on
    either native Linux release build host (`x86_64-unknown-linux-gnu` or
    `aarch64-unknown-linux-gnu`).
    """
    resolve = metadata.get("resolve") or {}
    nodes_by_id = {node["id"]: node for node in resolve.get("nodes", [])}
    if not nodes_by_id:
        return visited_pkgs

    packages_by_id = {pkg["id"]: pkg for pkg in metadata.get("packages", [])}
    selected_by_id = {pkg["id"]: pkg for pkg in visited_pkgs}

    build_host_queue: list[str] = []
    seen_build_host: set[str] = set()

    for pid, pkg in list(selected_by_id.items()):
        if any(
            "proc-macro" in (t.get("kind") or []) for t in (pkg.get("targets") or [])
        ):
            build_host_queue.append(pid)
        node = nodes_by_id.get(pid)
        if not node:
            continue
        for dep in node.get("deps", []):
            dep_kinds = dep.get("dep_kinds") or []
            if any(
                dk.get("kind") == "build"
                and target_matches_shipped_linux_host(
                    dk.get("target"), fips_graph=fips_graph
                )
                for dk in dep_kinds
            ):
                build_host_queue.append(dep["pkg"])

    while build_host_queue:
        bpid = build_host_queue.pop()
        if bpid in seen_build_host:
            continue
        seen_build_host.add(bpid)
        if bpid in packages_by_id:
            selected_by_id[bpid] = packages_by_id[bpid]
        node = nodes_by_id.get(bpid)
        if not node:
            continue
        for dep in node.get("deps", []):
            dep_kinds = dep.get("dep_kinds") or []
            if any(
                dk.get("kind") in (None, "build")
                and target_matches_shipped_linux_host(
                    dk.get("target"), fips_graph=fips_graph
                )
                for dk in dep_kinds
            ):
                build_host_queue.append(dep["pkg"])

    return [selected_by_id[pid] for pid in sorted(selected_by_id)]


def collect_runtime_packages(
    metadata: dict,
    repo_root: Path,
    *,
    root_name: str = "aisix-server",
    active_tree_lines: set[str] | None = None,
    fips_graph: bool = False,
    targets: tuple[str, ...] = SHIPPED_LINUX_TARGETS,
) -> list[dict]:
    """Return all packages reachable from `root_name` via non-dev dependencies."""
    all_packages = metadata.get("packages", [])
    packages_by_id = {pkg["id"]: pkg for pkg in all_packages}
    workspace_ids = set(metadata.get("workspace_members", []))

    roots = [
        pid
        for pid in workspace_ids
        if packages_by_id.get(pid, {}).get("name") == root_name
    ]
    if len(roots) != 1:
        raise RuntimeError(
            f"expected unique workspace root {root_name!r}, found {len(roots)}"
        )

    bench_prefix = str((repo_root / "bench").resolve()) + os.sep

    if active_tree_lines is not None:
        visited_pkgs = resolve_tree_lines_to_packages(active_tree_lines, all_packages)
        if targets == SHIPPED_LINUX_TARGETS:
            visited_pkgs = augment_with_linux_host_build_dependencies(
                visited_pkgs,
                metadata,
                fips_graph=fips_graph,
            )
    else:
        resolve = metadata.get("resolve") or {}
        nodes_by_id = {node["id"]: node for node in resolve.get("nodes", [])}
        visited: set[str] = set()
        stack = list(roots)

        while stack:
            current = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            node = nodes_by_id.get(current)
            if node is None:
                raise RuntimeError(f"missing resolve node for package id {current!r}")
            for dep in node.get("deps", []):
                dep_kinds = dep.get("dep_kinds") or []
                if any(dk.get("kind") in (None, "build") for dk in dep_kinds):
                    stack.append(dep["pkg"])
        visited_pkgs = [packages_by_id[pid] for pid in sorted(visited)]

    result: list[dict] = []
    for pkg in visited_pkgs:
        manifest_path = str(Path(pkg["manifest_path"]).resolve())
        if manifest_path.startswith(bench_prefix):
            raise RuntimeError(
                f"excluded bench crate {pkg['name']} unexpectedly entered runtime graph"
            )
        result.append(pkg)
    return result


def parse_cargo_lock_packages(lock_path: Path) -> list[dict[str, str]]:
    """Parse `[[package]]` entries from `Cargo.lock`."""
    raw = lock_path.read_text(encoding="utf-8")
    if tomllib is not None:
        parsed = tomllib.loads(raw)
        entries = parsed.get("package", [])
        return [
            {
                k: str(v)
                for k, v in entry.items()
                if isinstance(k, str) and isinstance(v, str)
            }
            for entry in entries
            if isinstance(entry, dict)
        ]

    packages: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    for raw_line in raw.splitlines():
        line = raw_line.strip()
        if line == "[[package]]":
            if current is not None:
                packages.append(current)
            current = {}
            continue
        if line.startswith("[") and current is not None:
            packages.append(current)
            current = None
            continue
        if current is not None:
            kv = _LOCK_KV_RE.match(line)
            if kv:
                current[kv.group(1)] = kv.group(2)
    if current is not None:
        packages.append(current)
    return packages


def verify_notice_file(repo_root: Path) -> list[str]:
    """Verify `NOTICE` contains OpenSSL, SSLeay, and complete jitterentropy copyrights."""
    violations: list[str] = []
    notice_path = repo_root / NOTICE_FILENAME
    if not notice_path.is_file():
        violations.append(f"missing {NOTICE_FILENAME} at repository root")
        return violations

    content = notice_path.read_text(encoding="utf-8", errors="replace")
    for required_line in REQUIRED_NOTICE_LINES:
        if required_line not in content:
            violations.append(
                f"{NOTICE_FILENAME} is missing required attribution line {required_line!r}"
            )
    return violations


def verify_aws_lc_fips_license_file(
    repo_root: Path,
    packages: list[dict],
    *,
    expected_version: str = EXPECTED_AWS_LC_FIPS_SYS_VERSION,
    expected_source: str = EXPECTED_AWS_LC_FIPS_SYS_SOURCE,
    expected_checksum: str = EXPECTED_AWS_LC_FIPS_SYS_CHECKSUM,
    expected_sha256: str = EXPECTED_AWS_LC_FIPS_LICENSE_SHA256,
    require_license_file: bool = False,
) -> list[str]:
    """Verify `LICENSE-aws-lc-fips`, `NOTICE`, and active `aws-lc-fips-sys` lockfile pin."""
    violations: list[str] = []
    fips_pkgs = [pkg for pkg in packages if pkg["name"] == FIPS_OPENSSL_PACKAGE]
    if not fips_pkgs and not require_license_file:
        return violations

    valid_active_fips_pkgs: list[dict] = []
    for pkg in fips_pkgs:
        ver_ok = pkg.get("version") == expected_version
        src_ok = pkg.get("source") == expected_source
        if not ver_ok:
            violations.append(
                f"{FIPS_OPENSSL_PACKAGE}@{pkg.get('version')}: version drifted from "
                f"reviewed {expected_version!r}; refresh and re-verify {AWS_LC_FIPS_LICENSE_FILENAME}"
            )
        if not src_ok:
            violations.append(
                f"{FIPS_OPENSSL_PACKAGE}@{pkg.get('version')}: untrusted source "
                f"{pkg.get('source')!r}; expected {expected_source!r}"
            )
        if ver_ok and src_ok:
            valid_active_fips_pkgs.append(pkg)

    lock_path = repo_root / "Cargo.lock"
    if valid_active_fips_pkgs and lock_path.is_file():
        try:
            lock_pkgs = parse_cargo_lock_packages(lock_path)
        except Exception as exc:
            violations.append(f"failed to parse Cargo.lock: {exc}")
            lock_pkgs = []
        else:
            for active_pkg in valid_active_fips_pkgs:
                matching_lock = [
                    entry
                    for entry in lock_pkgs
                    if entry.get("name") == active_pkg.get("name")
                    and entry.get("version") == active_pkg.get("version")
                    and entry.get("source") == active_pkg.get("source")
                ]
                if not matching_lock:
                    violations.append(
                        f"Cargo.lock is missing [[package]] entry for "
                        f"{FIPS_OPENSSL_PACKAGE}@{expected_version} from {expected_source}"
                    )
                for entry in matching_lock:
                    cksum = entry.get("checksum")
                    if cksum != expected_checksum:
                        violations.append(
                            f"Cargo.lock {FIPS_OPENSSL_PACKAGE} checksum {cksum!r} != {expected_checksum!r}"
                        )

    lic_path = repo_root / AWS_LC_FIPS_LICENSE_FILENAME
    if not lic_path.is_file():
        violations.append(
            f"missing {AWS_LC_FIPS_LICENSE_FILENAME} at repository root (required for {FIPS_OPENSSL_PACKAGE})"
        )
        return violations

    raw_bytes = lic_path.read_bytes()
    content = raw_bytes.decode("utf-8", errors="replace")
    if not content.strip():
        violations.append(f"{AWS_LC_FIPS_LICENSE_FILENAME} is empty")
        return violations

    for marker in REQUIRED_AWS_LC_FIPS_SECTIONS:
        if marker not in content:
            violations.append(
                f"{AWS_LC_FIPS_LICENSE_FILENAME} is incomplete: missing section/notice {marker!r}"
            )

    actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    if actual_sha256 != expected_sha256:
        violations.append(
            f"{AWS_LC_FIPS_LICENSE_FILENAME} SHA-256 mismatch: expected {expected_sha256}, got {actual_sha256}"
        )

    if require_license_file or (repo_root / NOTICE_FILENAME).is_file():
        violations.extend(verify_notice_file(repo_root))

    return violations


def evaluate_metadata(
    metadata: dict,
    repo_root: Path,
    *,
    fips_graph: bool,
    root_name: str = "aisix-server",
    active_tree_lines: set[str] | None = None,
    targets: tuple[str, ...] = SHIPPED_LINUX_TARGETS,
    require_fips_license_file: bool = False,
) -> list[str]:
    """Validate all runtime packages reachable from `root_name`."""
    workspace_ids = set(metadata.get("workspace_members", []))
    packages = collect_runtime_packages(
        metadata,
        repo_root,
        root_name=root_name,
        active_tree_lines=active_tree_lines,
        fips_graph=fips_graph,
        targets=targets,
    )
    violations: list[str] = []

    for pkg in packages:
        name = pkg["name"]
        version = pkg["version"]
        lic = pkg.get("license")
        if pkg["id"] in workspace_ids:
            if lic != "Apache-2.0":
                violations.append(
                    f"{name}@{version} (workspace): expected license 'Apache-2.0', got {lic!r}"
                )
            continue
        ok, reason = is_license_permitted(
            name,
            lic,
            fips_graph=fips_graph,
            package_version=version,
            package_source=pkg.get("source"),
        )
        if not ok:
            lic_file = pkg.get("license_file")
            if lic_file and not (lic and lic.strip()):
                reason = f"{reason} (license_file={lic_file!r} without SPDX license field)"
            violations.append(f"{name}@{version}: {reason}")

    if fips_graph:
        violations.extend(
            verify_aws_lc_fips_license_file(
                repo_root,
                packages,
                require_license_file=require_fips_license_file,
            )
        )

    return violations


def discover_graphs(
    base_metadata: dict,
) -> list[tuple[str, tuple[str, ...], bool, str, tuple[str, ...]]]:
    """Return `(label, extra_args, fips_graph, root_name, targets)` for required roots."""
    packages_by_id = {pkg["id"]: pkg for pkg in base_metadata.get("packages", [])}
    ws_pkgs = [
        packages_by_id[pid]
        for pid in base_metadata.get("workspace_members", [])
        if pid in packages_by_id
    ]
    ws_by_name = {pkg["name"]: pkg for pkg in ws_pkgs}

    missing = [
        req for req in REQUIRED_PRODUCTION_WORKSPACE_MEMBERS if req not in ws_by_name
    ]
    if missing:
        raise RuntimeError(
            f"Cargo workspace is missing required production member(s): {', '.join(missing)}"
        )

    return [
        (
            "default (-p aisix-server --bin aisix)",
            (),
            False,
            "aisix-server",
            SHIPPED_LINUX_TARGETS,
        ),
        (
            "fips (-p aisix-server --bin aisix --features aisix-server/fips)",
            ("--features", "aisix-server/fips"),
            True,
            "aisix-server",
            SHIPPED_LINUX_TARGETS,
        ),
        (
            "pii-wasm (-p aisix-pii-wasm)",
            (),
            False,
            "aisix-pii-wasm",
            SHIPPED_WASM_TARGETS,
        ),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to the Cargo workspace root (defaults to repository root).",
    )
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()

    try:
        base_metadata = run_cargo_metadata(repo_root, [])
        graphs = discover_graphs(base_metadata)

        metadata_cache: dict[tuple[tuple[str, ...], bool], dict] = {
            ((), False): base_metadata
        }

        all_violations: list[str] = []
        for label, extra_args, fips_graph, root_name, targets in graphs:
            cache_key = (extra_args, fips_graph)
            if cache_key not in metadata_cache:
                metadata_cache[cache_key] = run_cargo_metadata(
                    repo_root,
                    list(extra_args),
                    fips_graph=fips_graph,
                )
            metadata = metadata_cache[cache_key]
            active_lines = run_cargo_tree_active_lines(
                repo_root,
                root_name,
                list(extra_args),
                targets=targets,
                fips_graph=fips_graph,
            )
            pkgs = collect_runtime_packages(
                metadata,
                repo_root,
                root_name=root_name,
                active_tree_lines=active_lines,
                fips_graph=fips_graph,
                targets=targets,
            )
            violations = evaluate_metadata(
                metadata,
                repo_root,
                fips_graph=fips_graph,
                root_name=root_name,
                active_tree_lines=active_lines,
                targets=targets,
                require_fips_license_file=fips_graph,
            )
            if violations:
                for v in violations:
                    all_violations.append(f"[{label}] {v}")
            else:
                print(f"OK [{label}]: verified {len(pkgs)} runtime packages")
    except RuntimeError as exc:
        print(f"License compliance check FAILED: {exc}", file=sys.stderr)
        return 1

    if all_violations:
        print("License compliance check FAILED:", file=sys.stderr)
        for v in all_violations:
            print(f"  - {v}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
