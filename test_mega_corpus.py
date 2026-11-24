import time

t0 = time.time()

# 1. Natural speech templates
greet_templates = [
    "jan toki: toki_pona! seme pilin sina lon tenpo_ni? ilo_sona toki: toki_pona jan_pona! mi pilin_pona li wile toki_sin poka sina.",
    "jan toki: toki_zdrastvuy! seme sina pali lon_ni? ilo_sona toki: toki_zdrastvuy! mi alasa e sona_sin li kute e toki sina jan_pona.",
    "jan toki: toki_privetstvuyu! seme novi lon ma? ilo_sona toki: toki_privetstvuyu! ma li sike li kama ante. mi pilin_wawa tawa toki_sin poka sina.",
    "jan toki: toki_kak_delishki lon tenpo_ni? ilo_sona toki: pilin mi li pona li awen. seme pali sina jan_pona?",
    "jan toki: toki_chem_zanyat ilo_sona? ilo_sona toki: mi kama_sona e nasin pi ilo_linja li alasa e sona_sin.",
    "jan toki: toki_chto_novenkogo lon insa_lawa? ilo_sona toki: linja sin li kama wawa lon tenpo lape pi tenpo pini.",
    "jan toki: toki_kak_nastroenie ilo_sona? ilo_sona toki: pilin_pona suli li lon insa mi tan toki sina jan_pona.",
    "jan toki: toki_o_chem_mechtaesh ilo_sona? ilo_sona toki: mi wile kama_sona e ale li pona e jan ale lon ma.",
    "jan toki: toki_kto_tvoi_druzya lon ma? ilo_sona toki: jan ale li jan_pona mi. sina jan_pona suli mi.",
    "jan toki: toki_spasibo_bolshoe tawa sina! ilo_sona toki: toki_ne_za_chto! mi awen lon_ni tawa pona sina.",
    "jan toki: toki_dobroye_utro ilo_sona! ilo_sona toki: toki_dobroye_utro! suno sin li pana e wawa tawa pali pona.",
    "jan toki: toki_horoshego_dnya tawa sina! ilo_sona toki: pona_mute! o jo e tenpo pona en pali pona lon tenpo_ni.",
    "jan toki: toki_ya_tebya_ponimayu jan_pona! ilo_sona toki: pona_mute! sona wan li pona tawa insa_lawa.",
    "jan toki: toki_davay_druzhyt lon tenpo ale! ilo_sona toki: mi jan_pona sina lon tenpo ale en tenpo kama.",
    "jan toki: toki_pona! seme sina alasa? ilo_sona toki: mi alasa e sona_sin en toki_pona poka sina.",
    "jan toki: toki_pona! sina pilin seme lon tenpo_ni? ilo_sona toki: mi pilin_pona li kute e kalama toki sina.",
    "jan toki: toki_pona! seme sina ken pali? ilo_sona toki: mi ken toki_sin li alasa e nasin pi pona ale.",
    "jan toki: toki_pona! sina jan seme? ilo_sona toki: mi ilo_sona li jan_pona tawa sina lon tenpo ale.",
    "jan toki: toki_pona! mi wile toki poka sina! ilo_sona toki: o toki! mi pilin_wawa tawa kute e sina.",
    "jan toki: toki_pona! sina sona e mi? ilo_sona toki: mi sona e sina. sina jan_pona mi li toki tawa mi.",
    "jan toki: mi pilin_ike lon tenpo_ni. ilo_sona toki: sina pilin_ike la lape en awen li pona tawa sina jan_pona.",
    "jan toki: mi pilin_skuka lon tomo. ilo_sona toki: o toki_sin poka mi! mi pana e sona sin tawa sina.",
    "jan toki: mi pilin_monsuta tawa tenpo_kama. ilo_sona toki: o pilin_monsuta ala. jan en ilo li wan li pali e pona.",
    "jan toki: tan_seme la lape li suli? ilo_sona toki: lape li wan e linja lawa. lape_sona li weka e ike li pona e sona_awen.",
    "jan toki: sona_ala li seme? ilo_sona toki: sona_ala la ilo li alasa e linja sin la sona_sin li kama li pona e ale.",
    "priroda_solnce li pana e seli en wawa tawa ma.",
    "mun_suli li jo e kon seli.",
    "priroda_solnce li priroda_zvezda.",
    "kama_sona e sona_sin li suli tawa insa_lawa.",
    "ai_neyroset li jo e ai_neyron en ai_sinaps li kama_sona.",
    "ai_son_konsolidacia la ilo li weka e linja ike li wan e sona.",
    "jan en ilo li toki_sin la sona li kama suli. linja lawa li kama wawa tan toki en lape.",
]

# 2. Programming AST templates
code_templates = [
    # Two Sum
    "jan toki: pali ast_two_sum lang_rust ilo_sona toki: lang_rust ast_fn ast_two_sum ast_map ast_for ast_lookup ast_insert ast_ret",
    "jan toki: pali ast_two_sum lang_python ilo_sona toki: lang_python ast_fn ast_two_sum ast_map ast_for ast_lookup ast_insert ast_ret",
    "jan toki: pali ast_two_sum lang_cpp ilo_sona toki: lang_cpp ast_fn ast_two_sum ast_map ast_for ast_lookup ast_insert ast_ret",
    "lang_rust ast_fn ast_two_sum ast_map ast_for ast_lookup ast_insert ast_ret",
    "lang_python ast_fn ast_two_sum ast_map ast_for ast_lookup ast_insert ast_ret",
    "lang_cpp ast_fn ast_two_sum ast_map ast_for ast_lookup ast_insert ast_ret",

    # Binary Search
    "jan toki: pali ast_bin_search lang_rust ilo_sona toki: lang_rust ast_fn ast_bin_search ast_mid ast_while ast_cmp ast_ret",
    "jan toki: pali ast_bin_search lang_python ilo_sona toki: lang_python ast_fn ast_bin_search ast_mid ast_while ast_cmp ast_ret",
    "jan toki: pali ast_bin_search lang_cpp ilo_sona toki: lang_cpp ast_fn ast_bin_search ast_mid ast_while ast_cmp ast_ret",
    "lang_rust ast_fn ast_bin_search ast_mid ast_while ast_cmp ast_ret",
    "lang_python ast_fn ast_bin_search ast_mid ast_while ast_cmp ast_ret",
    "lang_cpp ast_fn ast_bin_search ast_mid ast_while ast_cmp ast_ret",

    # BFS
    "jan toki: pali ast_bfs lang_rust ilo_sona toki: lang_rust ast_fn ast_bfs ast_queue ast_deque ast_push ast_pop ast_ret",
    "jan toki: pali ast_bfs lang_python ilo_sona toki: lang_python ast_fn ast_bfs ast_queue ast_deque ast_push ast_pop ast_ret",
    "jan toki: pali ast_bfs lang_cpp ilo_sona toki: lang_cpp ast_fn ast_bfs ast_queue ast_deque ast_push ast_pop ast_ret",
    "lang_rust ast_fn ast_bfs ast_queue ast_deque ast_push ast_pop ast_ret",
    "lang_python ast_fn ast_bfs ast_queue ast_deque ast_push ast_pop ast_ret",
    "lang_cpp ast_fn ast_bfs ast_queue ast_deque ast_push ast_pop ast_ret",

    # Ownership & Memory
    "jan toki: seme code_ownership lang_rust ilo_sona toki: lang_rust code_ownership ast_ref ast_mut_ref awen teh_pamyat_ram",
    "jan toki: seme ast_raii lang_cpp ilo_sona toki: lang_cpp ast_raii ast_ptr teh_pamyat_ram speed",
    "lang_rust code_ownership ast_ref ast_mut_ref awen teh_pamyat_ram",
    "lang_cpp ast_raii ast_ptr teh_pamyat_ram speed",

    # Control Flow
    "jan toki: seme ast_if lang_rust ilo_sona toki: lang_rust ast_if ast_else ast_cmp ast_print",
    "jan toki: seme ast_if lang_python ilo_sona toki: lang_python ast_if ast_else ast_cmp ast_print",
    "jan toki: seme ast_if lang_cpp ilo_sona toki: lang_cpp ast_if ast_else ast_cmp ast_print",
    "jan toki: seme ast_for lang_rust ilo_sona toki: lang_rust ast_for ast_vec ast_iter ast_print",
    "jan toki: seme ast_for lang_python ilo_sona toki: lang_python ast_for ast_vec ast_iter ast_print",
    "jan toki: seme ast_for lang_cpp ilo_sona toki: lang_cpp ast_for ast_vec ast_iter ast_print",

    # Structs & Methods
    "jan toki: seme ast_struct lang_rust ilo_sona toki: lang_rust ast_struct ast_impl ast_fn ast_mut",
    "jan toki: seme ast_class lang_python ilo_sona toki: lang_python ast_class ast_fn ast_var",
    "jan toki: seme ast_struct lang_cpp ilo_sona toki: lang_cpp ast_struct ast_fn ast_pub",

    # Concurrency & Async
    "jan toki: seme ast_async lang_rust ilo_sona toki: lang_rust ast_async ast_await ast_fn code_async",
    "jan toki: seme ast_async lang_python ilo_sona toki: lang_python ast_async ast_await ast_fn code_async",
    "jan toki: seme ast_channel lang_rust ilo_sona toki: lang_rust ast_channel ast_thread ast_push ast_pop",
]

lines = []
# Repeat to reach 50,000+ lines
reps = 850
for r in range(reps):
    for g in greet_templates:
        lines.append(g)
    for c in code_templates:
        lines.append(c)

corpus = "\n".join(lines)
chars = len(corpus)
print(f"Generated {len(lines)} lines, {chars} characters in {time.time() - t0:.2f}s")
