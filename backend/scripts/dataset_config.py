"""Dataset provenance, canonical slug normalization, and roster definitions."""

from __future__ import annotations

import re
from typing import Dict, Set

SOURCE_PROVENANCE: Dict[str, Dict[str, str]] = {
    "omkar_india": {
        "source_url": "https://www.kaggle.com/datasets/omkarjc27/indian-cricketers-images",
        "licence": "CC0 / Original Authors (scraped from web; attribution unverified)",
    },
    "omkar_faces": {
        "source_url": "https://www.kaggle.com/datasets/omkarjc27/cricket-players-faces",
        "licence": "Original Authors (scraped from web; non-commercial academic use)",
    },
    "avirat": {
        "source_url": "https://www.kaggle.com/datasets/aviratgupta/indian-cricketers-dataset",
        "licence": "Kaggle Default / Unspecified (web-collected; academic use only)",
    },
    "stats_seed": {
        "source_url": "https://www.kaggle.com/datasets/ysthehurricane/all-indian-odi-and-test-cricketers-with-statistics",
        "licence": "Kaggle / Wikipedia-derived historical cricket tables",
    },
}

CORE_15_SLUGS: Set[str] = {
    "bhuvneshwar_kumar",
    "dinesh_karthik",
    "hardik_pandya",
    "jasprit_bumrah",
    "kedar_jadhav",
    "kl_rahul",
    "kuldeep_yadav",
    "mohammed_shami",
    "ms_dhoni",
    "ravindra_jadeja",
    "rohit_sharma",
    "shikhar_dhawan",
    "vijay_shankar",
    "virat_kohli",
    "yuzvendra_chahal",
}

# Indian players appearing in omkarjc27/cricket-players-faces (must NEVER enter unknown set)
OMKAR_FACES_INDIAN_SLUGS: Set[str] = {
    "bhuvneshwar_kumar",
    "dinesh_karthik",
    "hardik_pandya",
    "jasprit_bumrah",
    "kl_rahul",
    "kuldeep_yadav",
    "ms_dhoni",
    "ravindra_jadeja",
    "rohit_sharma",
    "shikhar_dhawan",
    "vijay_shankar",
    "virat_kohli",
}

# Curated roster expansion from aviratgupta/indian-cricketers-dataset (Legends + Current Stars)
EXPANSION_SLUGS: Set[str] = {
    "sachin_tendulkar",
    "sourav_ganguly",
    "rahul_dravid",
    "anil_kumble",
    "virender_sehwag",
    "yuvraj_singh",
    "harbhajan_singh",
    "zaheer_khan",
    "kapil_dev",
    "sunil_gavaskar",
    "vvs_laxman",
    "gautam_gambhir",
    "suresh_raina",
    "ashish_nehra",
    "ishant_sharma",
    "ravichandran_ashwin",
    "ajinkya_rahane",
    "cheteshwar_pujara",
    "rishabh_pant",
    "shubman_gill",
    "suryakumar_yadav",
    "shreyas_iyer",
    "mohammed_siraj",
    "ishan_kishan",
    "sanju_samson",
    "axar_patel",
    "shardul_thakur",
    "washington_sundar",
    "deepak_chahar",
    "prithvi_shaw",
    "umesh_yadav",
    "irfan_pathan",
    "smriti_mandhana",
    "harmanpreet_kaur",
    "jhulan_goswami",
}

SLUG_ALIASES: Dict[str, str] = {
    "k l rahul": "kl_rahul",
    "kl rahul": "kl_rahul",
    "m s dhoni": "ms_dhoni",
    "ms dhoni": "ms_dhoni",
    "m s k prasad": "msk_prasad",
    "v v s laxman": "vvs_laxman",
    "r p singh": "rp_singh",
    "b s chandrasekhar": "bs_chandrasekhar",
    "v b chandrasekhar": "vb_chandrasekhar",
    "v r v singh": "vrv_singh",
    "t a sekhar": "ta_sekhar",
    "t e srinivasan": "te_srinivasan",
}

FOREIGN_PLAYER_COUNTRIES: Dict[str, str] = {
    "aaron_finch": "Australia",
    "adam_zampa": "Australia",
    "adil_rashid": "England",
    "alex_carey": "Australia",
    "andre_russell": "West Indies",
    "angelo_mathews": "Sri Lanka",
    "anrich_nortje": "South Africa",
    "avishka_fernando": "Sri Lanka",
    "babar_azam": "Pakistan",
    "ben_stokes": "England",
    "chris_morris": "South Africa",
    "dale_steyn": "South Africa",
    "david_warner": "Australia",
    "eoin_morgan": "England",
    "faf_du_plessis": "South Africa",
    "fakhar_zaman": "Pakistan",
    "gulbadin_naib": "Afghanistan",
    "imam_ul_haq": "Pakistan",
    "isuru_udana": "Sri Lanka",
    "jason_behrendorff": "Australia",
    "jason_holder": "West Indies",
    "jason_roy": "England",
    "jeevan_mendis": "Sri Lanka",
    "joe_root": "England",
    "jonny_bairstow": "England",
    "jos_buttler": "England",
    "jp_duminy": "South Africa",
    "kane_williamson": "New Zealand",
    "kemar_roach": "West Indies",
    "kusal_perera": "Sri Lanka",
    "lasith_malinga": "Sri Lanka",
    "lungi_ngidi": "South Africa",
    "marcus_stoinis": "Australia",
    "mitchell_starc": "Australia",
    "moeen_ali": "England",
    "mohammad_hafeez": "Pakistan",
    "mujeeb_ur_rahman": "Afghanistan",
    "mushfiqur_rahim": "Bangladesh",
    "nathan_coulter_nile": "Australia",
    "nicholas_pooran": "West Indies",
    "pat_cummins": "Australia",
    "quinton_de_kock": "South Africa",
    "rashid_khan": "Afghanistan",
    "ross_taylor": "New Zealand",
    "samiullah_shinwari": "Afghanistan",
    "sarfaraz_ahmed": "Pakistan",
    "shadab_khan": "Pakistan",
    "shakib_al_hasan": "Bangladesh",
    "shimron_hetmyer": "West Indies",
    "shoaib_malik": "Pakistan",
    "steve_smith": "Australia",
    "tabraiz_shamsi": "South Africa",
    "thisara_perera": "Sri Lanka",
    "tom_curran": "England",
    "trent_boult": "New Zealand",
}


def normalize_player_slug(raw_folder_name: str) -> str:
    """Map dataset-specific folder names and spelling variants to one canonical slug."""
    cleaned = re.sub(r"\d+$", "", raw_folder_name.strip())
    cleaned = cleaned.lower().replace(".", " ").replace("_", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if cleaned in SLUG_ALIASES:
        return SLUG_ALIASES[cleaned]
    return re.sub(r"[^a-z0-9]+", "_", cleaned).strip("_")


def slug_to_display_name(slug: str) -> str:
    special = {
        "kl_rahul": "KL Rahul",
        "ms_dhoni": "MS Dhoni",
        "vvs_laxman": "VVS Laxman",
        "rp_singh": "RP Singh",
        "msk_prasad": "MSK Prasad",
    }
    if slug in special:
        return special[slug]
    return " ".join(part.capitalize() for part in slug.split("_"))
