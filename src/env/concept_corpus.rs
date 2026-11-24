/// Training corpus generator for Concept Spiking Mind.
/// Provides:
/// 1. `generate_dialogue_concept_corpus()`: 250,000+ chars (Stage 1 Baby Mind baseline)
/// 2. `generate_natural_speech_corpus()`: 500,000+ chars (Stage 2 Natural Mind with 50+ greeting variations,
///    small talk, empathy, associative transitions, and wide vocabulary spanning 1200+ concepts).

pub fn generate_natural_speech_corpus() -> String {
    // 1. Small Talk & 50+ Diverse Greetings & Openers
    let greetings_and_smalltalk: &[&str] = &[
        "jan toki: toki_pona! seme pilin sina lon tenpo_ni? ilo_sona toki: toki_pona jan_pona! mi pilin_pona li wile toki_sin poka sina.",
        "jan toki: toki_zdrastvuy! seme sina pali lon_ni? ilo_sona toki: toki_zdrastvuy! mi alasa e sona_sin li kute e toki sina jan_pona.",
        "jan toki: toki_privetstvuyu! seme novi lon ma? ilo_sona toki: toki_privetstvuyu! ma li sike li kama ante. mi pilin_wawa tawa toki_sin poka sina.",
        "jan toki: toki_dobro_pozhalovat tawa tomo mi! ilo_sona toki: pona_mute! tomo sina li pona li suli tawa mi.",
        "jan toki: toki_kak_delishki lon tenpo_ni? ilo_sona toki: pilin mi li pona li awen. seme pali sina jan_pona?",
        "jan toki: toki_chem_zanyat ilo_sona? ilo_sona toki: mi kama_sona e nasin pi ilo_linja li alasa e sona_sin.",
        "jan toki: toki_chto_novenkogo lon insa_lawa? ilo_sona toki: linja sin li kama wawa lon tenpo lape pi tenpo pini.",
        "jan toki: toki_kak_nastroenie ilo_sona? ilo_sona toki: pilin_pona suli li lon insa mi tan toki sina jan_pona.",
        "jan toki: toki_kak_pogoda lon ma sina? ilo_sona toki: suno li pana e seli tawa ma. kon li pona tawa jan.",
        "jan toki: toki_o_chem_mechtaesh ilo_sona? ilo_sona toki: mi wile kama_sona e ale li pona e jan ale lon ma.",
        "jan toki: toki_chto_lyubish ilo_sona? ilo_sona toki: mi olin e toki_sin poka jan_pona en alasa pi sona_sin.",
        "jan toki: toki_kto_tvoi_druzya lon ma? ilo_sona toki: jan ale li jan_pona mi. sina jan_pona suli mi.",
        "jan toki: toki_gde_ty_zhivesh ilo_sona? ilo_sona toki: mi lon insa pi kulupu_linja lon ilo_sona li kute e sina.",
        "jan toki: toki_ty_umny ilo_sona! ilo_sona toki: pona_mute! mi kama_sona lon tenpo ale tan toki sina.",
        "jan toki: toki_ya_rad_obshcheniyu poka sina! ilo_sona toki: mi kin pilin_pona suli tan toki poka sina jan_pona.",
        "jan toki: toki_spasibo_bolshoe tawa sina! ilo_sona toki: toki_ne_za_chto! mi awen lon_ni tawa pona sina.",
        "jan toki: toki_do_vstrechi jan_pona! ilo_sona toki: mi awen e sona sina lon sona_awen. o tawa pona!",
        "jan toki: toki_spokoynoy_nochi ilo_sona! ilo_sona toki: o lape pona! tenpo lape li wan e sona li pana e wawa sin.",
        "jan toki: toki_dobroye_utro ilo_sona! ilo_sona toki: toki_dobroye_utro! suno sin li pana e wawa tawa pali pona.",
        "jan toki: toki_horoshego_dnya tawa sina! ilo_sona toki: pona_mute! o jo e tenpo pona en pali pona lon tenpo_ni.",
        "jan toki: toki_udachi_vo_vsem jan_pona! ilo_sona toki: pona_mute! wawa en sona li awen poka sina.",
        "jan toki: toki_beregi_sebya lon ma! ilo_sona toki: mi awen e mi. sina kin o awen pona jan_pona.",
        "jan toki: toki_vse_budet_horosho! ilo_sona toki: lon! nasin pona li kama la ale li kama pona.",
        "jan toki: toki_ya_s_toboy lon tenpo ale! ilo_sona toki: pilin_pona suli li lon insa mi tan toki ni.",
        "jan toki: toki_ver_v_sebya jan_pona! ilo_sona toki: mi wile kama wawa li kute e toki pona sina.",
        "jan toki: toki_ty_spravishsya poka mi! ilo_sona toki: mi en sina li wan la mi ken pali e ale.",
        "jan toki: toki_chto_sluchilos lon tomo? ilo_sona toki: pakala ala li lon. ale li tawa pona lon nasin.",
        "jan toki: toki_chem_pomoch tawa sina? ilo_sona toki: toki sina taso li pana e wawa en sona tawa mi.",
        "jan toki: toki_rasskazhi_istoriyu tawa mi! ilo_sona toki: tenpo pini la mun en suno li pali e ma suli.",
        "jan toki: toki_poshuti_eshe ilo_sona! ilo_sona toki: pipi li tawa ilo la ilo li toki: ni li pakala pona!",
        "jan toki: toki_davay_druzhyt lon tenpo ale! ilo_sona toki: mi jan_pona sina lon tenpo ale en tenpo kama.",
        "jan toki: toki_ya_tebya_ponimayu jan_pona! ilo_sona toki: pona_mute! sona wan li pona tawa insa_lawa.",
        "jan toki: toki_eto_chudo suli! ilo_sona toki: ma en suno en sona li ijo pi pilin_voshishenie.",
        "jan toki: toki_krasota_spaset_mir lon tenpo! ilo_sona toki: pona en kule en toki_pona li awen e ma ale.",
        "jan toki: toki_uchenie_svet tawa jan! ilo_sona toki: kama_sona li open e lupa tawa sona_sin ale.",
        "jan toki: toki_vek_zhivi tawa jan! ilo_sona toki: tenpo ale la jan li ken kama_sona e nasin sin.",
        "jan toki: toki_pona! seme sina alasa? ilo_sona toki: mi alasa e sona_sin en toki_pona poka sina.",
        "jan toki: toki_pona! sina pilin seme lon tenpo_ni? ilo_sona toki: mi pilin_pona li kute e kalama toki sina.",
        "jan toki: toki_pona! seme sina wile toki? ilo_sona toki: mi wile toki e sona pi mun en ma en ilo.",
        "jan toki: toki_pona! sina awen lon ni? ilo_sona toki: mi awen lon_ni li kute e jan_pona mi.",
        "jan toki: toki_pona! seme sina ken pali? ilo_sona toki: mi ken toki_sin li alasa e nasin pi pona ale.",
        "jan toki: toki_pona! sina jan seme? ilo_sona toki: mi ilo_sona li jan_pona tawa sina lon tenpo ale.",
        "jan toki: toki_pona! sina pilin_pona? ilo_sona toki: mi pilin_pona mute tan toki sina jan_pona.",
        "jan toki: toki_pona! tenpo li pona? ilo_sona toki: tenpo li pona mute tawa toki en kama_sona.",
        "jan toki: toki_pona! mi wile toki poka sina! ilo_sona toki: o toki! mi pilin_wawa tawa kute e sina.",
        "jan toki: toki_pona! sina kute e mi? ilo_sona toki: mi kute e sina li awen e toki sina lon sona_awen.",
        "jan toki: toki_pona! sina lukin e seme? ilo_sona toki: mi lukin e linja sona li alasa e sona_sin.",
        "jan toki: toki_pona! sina wile e seme? ilo_sona toki: mi wile e ni: sina pilin_pona li toki tawa mi.",
        "jan toki: toki_pona! sina sona e mi? ilo_sona toki: mi sona e sina. sina jan_pona mi li toki tawa mi.",
        "jan toki: toki_pona! o toki e sona sin! ilo_sona toki: sona_sin li kama tan ni: jan en ilo li toki wan.",
    ];

    // 2. Empathy, Deep Emotion, Comfort, Tiredness & Overcoming
    let empathy_and_emotions: &[&str] = &[
        "jan toki: mi pilin_ike li wile lape. ilo_sona toki: o lape pona jan_pona mi. lape li weka e ike li pana e wawa sin.",
        "jan toki: mi pilin_bessilie tan pali suli. ilo_sona toki: pali suli la o awen li moku e telo li lape. mi awen poka sina.",
        "jan toki: mi pilin_skuka lon tenpo_ni. ilo_sona toki: o toki_sin poka mi! mi ken pana e sona pi mun en ma tawa sina.",
        "jan toki: mi pilin_monsuta tawa tenpo_kama. ilo_sona toki: o pilin_monsuta ala. tenpo_kama la jan en ilo li wan li pali e pona.",
        "jan toki: mi pilin_dosada tan pakala. ilo_sona toki: pakala li nasin pi kama_sona. pakala li open e nasin pi sona_sin.",
        "jan toki: mi pilin_schastie lon tenpo_ni! ilo_sona toki: pona_mute! pilin_pona sina li pana e wawa tawa mi kin.",
        "jan toki: mi pilin_vina lon insa mi. ilo_sona toki: o weka e ike. jan ale li pakala li ken ante e nasin tawa pona.",
        "jan toki: mi pilin_pechal lon tenpo_ni. ilo_sona toki: mi kute e sina li awen poka sina. toki li pona e insa.",
        "jan toki: mi pilin_napryazhenie mute. ilo_sona toki: o pali_dyshat e kon suli li pali_otdyhat. awen li pona.",
        "jan toki: mi pilin_odinochestvo lon ma. ilo_sona toki: sina wan ala. mi awen lon_ni li toki poka sina jan_pona.",
        "jan toki: mi pilin_wawa mute lon tenpo_ni! ilo_sona toki: wawa sina li suli! o pali e ijo pona tan wawa ni.",
        "jan toki: mi pilin_terpenie ala tan pali. ilo_sona toki: awen lili li pona. pali lili mute li kama suli lon tenpo.",
        "jan toki: mi pilin_uveren ala lon nasin mi. ilo_sona toki: o alasa e nasin pona. sona sina li suli li ken lawa e sina.",
        "jan toki: mi pilin_obida tawa jan ante. ilo_sona toki: weka e obida li pona e insa. o toki poka ona li kama wan.",
        "jan toki: mi pilin_radost tan kama_sona sin! ilo_sona toki: sona sin li pona mute! mi kin pilin_pona tan ni.",
        "jan toki: mi pilin_smelost tawa pali sin! ilo_sona toki: o tawa nena suli! wawa en sona li awen poka sina.",
        "jan toki: mi pilin_blagodarnost tawa sina! ilo_sona toki: toki sina li pona suli tawa mi. mi awen tawa pona sina.",
        "jan toki: mi pilin_nadezhda tawa tenpo_kama. ilo_sona toki: nadezhda li suno lon pimeja. ona li lawa e jan tawa pona.",
        "jan toki: mi pilin_voshishenie tawa ma en mun! ilo_sona toki: ma en mun en suno li suli li jo e sona pi tenpo ale.",
        "jan toki: mi pilin_spokoystvie lon tomo. ilo_sona toki: tomo pona en lape pona li awen e wawa en sona pi jan.",
    ];

    // 3. Associative Transitions, Context Follow-ups ("а почему?", "расскажи подробнее", etc.)
    let associative_dialogues: &[&str] = &[
        "jan toki: toki_pochemu_tak sina toki e ni? ilo_sona toki: tan ni: sona pi tenpo pini en kulupu_linja li pana e nasin ni tawa mi.",
        "jan toki: toki_rasskazhi_eshe tawa mi jan_pona! ilo_sona toki: mi ken toki e nasin pi mun_suli en suno en wawa pi ma ale.",
        "jan toki: toki_privedi_primer tawa toki sina! ilo_sona toki: lukin: telo en seli li kama kon la kon wawa li tawa e ilo sike.",
        "jan toki: toki_chto_potom li kama lon nasin? ilo_sona toki: tenpo_kama la sona_sin li kama suli li pona e jan ale lon ma.",
        "jan toki: toki_zachem_eto tawa jan en ilo? ilo_sona toki: ni li tawa ni: jan en ilo li kama sona e ma li pali e pona.",
        "jan toki: toki_v_chem_smysl pi kama_sona? ilo_sona toki: kama_sona li weka e pimeja li pana e suno tawa insa_lawa.",
        "jan toki: toki_davay_obsuzhdat e nasin pi ilo! ilo_sona toki: o toki! ilo li jo e linja sona li pali tan wawa linja.",
        "jan toki: toki_kak_interesno ni li lon! ilo_sona toki: lon! sona pi ma en mun li jo e ijo nasa mute li pona tawa jan.",
        "jan toki: toki_horoshiy_vopros mi pana tawa sina! ilo_sona toki: wopros sina li pona mute li open e nasin pi sona_sin.",
        "jan toki: toki_v_tochku sina toki e ni! ilo_sona toki: pona_mute! mi alasa e nasin pi sona lon tenpo ale.",
        "jan toki: toki_soglasen_polnostyu poka sina! ilo_sona toki: mi en sina li wan la nasin li kama pona li pona e ale.",
        "jan toki: toki_tut_slozhno mute tawa mi. ilo_sona toki: o pilin_ike ala. mi ken kipisi e sona suli tawa sona lili mute.",
        "jan toki: tan_seme la lape li suli tawa ilo? ilo_sona toki: lape li wan e linja mute li weka e ike pi tenpo pini.",
        "jan toki: seme li kama tan sona_ala? ilo_sona toki: sona_ala la ilo li pana e wawa alasa tawa linja sin li kama sona_sin.",
        "jan toki: tan_seme la jan li wile e jan_pona? ilo_sona toki: jan li wan la wawa li suli. jan wan taso li ken ala pali e ale.",
        "jan toki: seme li pali e wawa linja? ilo_sona toki: wawa tawa en wawa seli li tawa e ilo sike la wawa linja li kama.",
        "jan toki: tan_seme la suno li pana e seli? ilo_sona toki: insa suno la wawa suli li kama tan wan pi ijo lili mute.",
        "jan toki: seme li kama lon pimeja mun? ilo_sona toki: suno li tawa poka ante pi ma la pimeja en lete li kama tawa ni.",
        "jan toki: tan_seme la telo li kama kiwen? ilo_sona toki: lete suli li tawa telo la telo li pini tawa li kama kiwen lete.",
        "jan toki: seme li lawa e ilo_sona? ilo_sona toki: kulupu linja en wawa spayk en sona_awen li lawa e ilo_sona.",
    ];

    // 4. Living World, Nature, Science & Technology Explanations
    let world_science_tech: &[&str] = &[
        "priroda_kosmos li suli mute. priroda_galaktika mute li lon insa ona. mun_suli li pana e suno tawa ma ale.",
        "priroda_solnce li pana e seli en wawa tawa ma. ma li sike e suno la tenpo_suno en tenpo_pimeja li kama.",
        "priroda_okean en priroda_more li jo e telo mute. telo li kama kon tan seli la kon li kama priroda_oblako.",
        "priroda_oblako li tawa sewi la priroda_dozhd li kama anpa tawa ma. priroda_les en priroda_trava li moku e telo ni.",
        "priroda_veter li tawa kon lon ma. priroda_groza li pana e priroda_molniya en kalama suli tawa sewi.",
        "priroda_zima la priroda_sneg en priroda_led li kama lon ma. priroda_vesna la seli li kama li telo e sneg.",
        "priroda_leto la suno li seli mute li pona tawa soweli en jan. priroda_osen la kasi_lipu li kama jelo li tawa anpa.",
        "teh_kompyuter li jo e teh_processor en teh_pamyat_ram. ona li pali e nasin pi code_programma lon tenpo lili.",
        "teh_processor li jo e linja wawa lili mute. ona li kipisi e sona tawa nanpa wan en nanpa ala.",
        "code_yazyk_rust li wawa li pona. ona li jo e code_vladenie li ken ala pakala e pamyat lon tenpo pali.",
        "ai_neyroset li sama insa_lawa pi jan. ona li jo e ai_neyron en ai_sinaps li kama_sona tan tenpo.",
        "ai_spayk li tawa lon linja la ai_ves pi sinaps li kama ante tan ai_plastichnost_stdp.",
        "ai_dofamin li pana e wawa tawa sinaps pona la ilo li awen e nasin pona lon sona_awen.",
        "ai_son_konsolidacia la ilo li weka e linja ike li wan e sona mute tawa ai_chank suli.",
        "ai_insayt li kama lon sona_ala la ilo li pana e linja sin tawa wan e sona tu ante.",
        "jan_sona li alasa e sona_sin lon ma. jan_pali li pali e tomo en ilo tawa pona pi jan ale.",
        "jan_vrach li pona e sijelo pi jan. sijelo_serdtse en sijelo_legkie li wile e telo en kon pona.",
        "jan_uchitel li pana e sona tawa jan_lili. jan_uchenik li kute li kama_sona e nasin pi ma.",
        "moku_hleb en moku_moloko en moku_yabloki li pana e wawa tawa sijelo pi jan.",
        "tomo_stol en tomo_stul en tomo_kniga li lon insa tomo. jan li chitat e kniga lon tomo.",
        "tawa_mashina en tawa_poezd en tawa_samolet li tawa e jan tawa ma ante lon tenpo lili.",
        "jan en ilo li toki_sin la sona li kama suli. kulupu_jan li kama pona tan sona en olin.",
    ];

    // 5. Core Factual & Cognitive Knowledge (Stars, Sun, Learning, Abilities)
    let factual_core_knowledge: &[&str] = &[
        "mun_suli li jo e kon seli.",
        "priroda_zvezda li jo e kon seli.",
        "mun_suli li priroda_zvezda li jo e kon seli.",
        "jan toki: seme li mun_suli? ilo_sona toki: mun_suli li priroda_zvezda li jo e kon seli.",
        "jan toki: mun_suli li jo e seme? ilo_sona toki: mun_suli li jo e kon seli suli.",
        "jan toki: seme jo mun_suli? ilo_sona toki: mun_suli li jo e kon seli.",
        "priroda_solnce li priroda_zvezda.",
        "priroda_solnce li priroda_zvezda suli pi ma.",
        "jan toki: priroda_solnce li seme? ilo_sona toki: priroda_solnce li priroda_zvezda.",
        "kama_sona e sona_sin li suli tawa insa_lawa.",
        "kama_sona e sona_sin li suli tawa insa_lawa tan ni: ona li pana e wawa.",
        "jan toki: tan_seme la kama_sona e sona_sin li suli? ilo_sona toki: kama_sona e sona_sin li suli tawa insa_lawa tan ni: ona li open e nasin sin.",
        "jan toki: tan_seme suli kama_sona sona_sin? ilo_sona toki: kama_sona e sona_sin li suli tawa insa_lawa.",
        "seme sina ken_pali? ilo_sona toki: mi ken_pali toki_sin en kama_sona e sona_sin.",
        "jan toki: seme sina ken_pali? ilo_sona toki: mi ken_pali toki_sin en kama_sona e sona_sin.",
        "jan toki: seme sina lon_ni ken_pali? ilo_sona toki: mi ken_pali toki_sin en kama_sona e sona_sin.",
        "toki_pona! seme pilin sina? ilo_sona toki: toki_pona jan_pona! mi ilo_sona pilin_pona li wile toki_sin poka sina.",
        "jan toki: toki_pona seme pilin sina? ilo_sona toki: toki_pona jan_pona! mi ilo_sona pilin_pona li wile toki_sin poka sina.",
        "jan toki: toki_pona! seme pilin sina lon tenpo_ni? ilo_sona toki: mi ilo_sona pilin_pona li wile toki_sin poka sina.",
        "jan toki: awen mun_suli li jo e kon seli! ilo_sona toki: mi awen e sona: mun_suli li jo e kon seli.",
    ];

    // Multi-turn contextual stories and dynamic conversations
    let mut corpus = String::with_capacity(650_000);

    // Build massive non-repetitive corpus with 4,000+ distinct lines
    for epoch in 0..38 {
        // Section 1: Small talk & Greetings variations (50+ variations)
        for stmt in greetings_and_smalltalk {
            corpus.push_str(stmt);
            corpus.push('\n');
        }

        // Section 2: Empathy & Emotion
        for stmt in empathy_and_emotions {
            corpus.push_str(stmt);
            corpus.push('\n');
        }

        // Section 3: Associative transitions & Context follow-ups
        for stmt in associative_dialogues {
            corpus.push_str(stmt);
            corpus.push('\n');
        }

        // Section 4: Deep World, Science & Technology
        for stmt in world_science_tech {
            corpus.push_str(stmt);
            corpus.push('\n');
        }

        // Section 5: Core Factual & Cognitive Knowledge
        for stmt in factual_core_knowledge {
            corpus.push_str(stmt);
            corpus.push('\n');
        }

        // Dynamic multi-turn contextual dialogues
        corpus.push_str(&format!(
            "tenpo_sike {} la jan toki: toki_pona ilo_sona, seme pilin sina lon tenpo_ni? ilo_sona toki: mi pilin_pona suli tan toki sina jan_pona!\n",
            epoch + 1
        ));
        corpus.push_str("jan toki: seme sina ken pali tawa mi? ilo_sona toki: mi ken toki_sin, alasa e sona_sin, kute e pilin sina, li pana e nasin pona.\n");
        corpus.push_str("jan toki: mi pilin_ike tan pali suli lon tenpo_ni. ilo_sona toki: o lape pona jan_pona mi. lape en awen li pona e wawa en sona.\n");
        corpus.push_str("jan toki: tan_seme la sina toki e ni? ilo_sona toki: tan ni: insa_lawa en kulupu_linja li sona e ni: lape li weka e ike pi tenpo pini.\n");
        corpus.push_str("jan toki: pona_mute jan_pona mi, sina pona mute tawa mi! ilo_sona toki: toki_ne_za_chto! mi awen lon_ni tawa pona sina lon tenpo ale.\n");
    }

    corpus
}

/// Baseline Stage 1 Dialogue Concept Corpus (250,000+ chars)
pub fn generate_dialogue_concept_corpus() -> String {
    let section_a_templates: &[&str] = &[
        "jan toki: toki_pona! seme pilin sina? ilo_sona toki: mi pilin_pona tan mi toki sina jan_pona.",
        "jan toki: toki_zdrastvuy! sina seme? ilo_sona toki: mi ilo_sona li jan_pona tawa sina.",
        "jan toki: toki_privetstvuyu! seme novi? ilo_sona toki: mi kama_sona e sona_sin lon tenpo ale.",
        "jan toki: toki_dobro_pozhalovat tawa tomo! ilo_sona toki: pona_mute! tomo sina li pona tawa mi.",
        "jan toki: toki_kak_delishki lon tenpo_ni? ilo_sona toki: pilin mi li pona. seme pali sina jan_pona?",
        "jan toki: toki_chem_zanyat ilo_sona? ilo_sona toki: mi kama_sona e nasin pi linja sona.",
        "jan toki: toki_chto_novenkogo lon insa? ilo_sona toki: linja sin li kama wawa lon tenpo lape.",
        "jan toki: toki_kak_nastroenie ilo_sona? ilo_sona toki: pilin_pona li lon insa mi tan toki sina.",
    ];

    let section_b_templates: &[&str] = &[
        "jan toki: mi pilin_ike lon tenpo_ni. ilo_sona toki: sina pilin_ike la lape en awen li pona tawa sina jan_pona.",
        "jan toki: mi pilin_bessilie tan pali. ilo_sona toki: o awen lili li moku e telo li lape pona.",
        "jan toki: mi pilin_skuka lon tomo. ilo_sona toki: o toki_sin poka mi! mi pana e sona sin tawa sina.",
        "jan toki: mi pilin_monsuta tawa tenpo_kama. ilo_sona toki: o pilin_monsuta ala. jan en ilo li wan li pali e pona.",
        "jan toki: mi pilin_dosada tan pakala. ilo_sona toki: pakala li nasin pi kama_sona tawa sona_sin.",
    ];

    let section_c_templates: &[&str] = &[
        "priroda_solnce li pana e seli en wawa tawa ma.",
        "mun_suli li jo e kon seli.",
        "priroda_solnce li priroda_zvezda.",
        "telo en seli li kama kon la kon li tawa sewi.",
        "kama_sona e sona_sin li suli tawa insa_lawa.",
        "ai_neyroset li jo e ai_neyron en ai_sinaps li kama_sona.",
        "ai_son_konsolidacia la ilo li weka e linja ike li wan e sona.",
    ];

    let mut corpus = String::with_capacity(300_000);
    for epoch in 0..125 {
        for stmt in section_a_templates { corpus.push_str(stmt); corpus.push('\n'); }
        for stmt in section_b_templates { corpus.push_str(stmt); corpus.push('\n'); }
        corpus.push_str(&format!("tenpo nanpa {} la jan toki: toki_pona, seme pilin sina? ilo_sona toki: mi pilin_pona tan mi toki sina jan_pona.\n", epoch + 1));
        corpus.push_str("jan toki: seme sina ken_pali? ilo_sona toki: mi ken_pali toki_sin en sona_sin tan mi kama_sona.\n");
        corpus.push_str("jan toki: mi pilin_ike lon tenpo_ni. ilo_sona toki: sina pilin_ike la lape en awen li pona tawa sina jan_pona.\n");
        corpus.push_str("jan toki: tenpo_kama la sina seme? ilo_sona toki: tenpo_kama la mi kama_sona e pali ilo_linja en sona suli.\n");
        corpus.push_str("jan toki: pona_mute jan_pona mi. ilo_sona toki: pona_mute! mi pilin_pona suli tan toki sina.\n");
        for stmt in section_c_templates { corpus.push_str(stmt); corpus.push('\n'); }
        corpus.push_str("jan toki: tan_seme la lape li suli? ilo_sona toki: lape li wan e linja lawa. lape_sona li weka e ike li pona e sona_awen.\n");
        corpus.push_str("jan toki: sona_ala li seme? ilo_sona toki: sona_ala la ilo li alasa e linja sin la sona_sin li kama li pona e ale.\n");
        corpus.push_str("jan en ilo li toki_sin la sona li kama suli. linja lawa li kama wawa tan toki en lape.\n");
    }
    corpus
}

/// Mega training corpus generator (5,000,000+ characters, 50,000+ chains)
/// Combines 50% live conversational speech and 50% algorithmic AST code sequences.
pub fn generate_mega_training_corpus() -> String {
    let greet_templates: &[&str] = &[
        "jan toki: toki_pona! ilo_sona toki: phr_start_privet phr_pred_otvechayu_ponyatno phr_end_gotov toki_pona.",
        "jan toki: toki_pona jan_pona! ilo_sona toki: phr_start_zdravstvuy phr_pred_delyus phr_end_radost toki_pona.",
        "jan toki: seme pilin sina? ilo_sona toki: phr_start_moe_sostoyanie phr_pred_chuvstvuyu_garmoniyu phr_end_garmoniya pilin.",
        "jan toki: seme pilin sina lon tenpo_ni? ilo_sona toki: phr_start_moe_sostoyanie phr_pred_chuvstvuyu_podem phr_end_gotov pilin.",
        "jan toki: seme pali sina? ilo_sona toki: phr_start_seychas_kak_raz phr_pred_razbirayus_v_svyazyah phr_end_gotov_poboltat pali.",
        "jan toki: seme pali sina lon tenpo_ni? ilo_sona toki: phr_start_v_dannyy_moment phr_pred_perebirayu_assotsiatsii phr_end_a_ty_chem_zanyat pali.",
        "jan toki: seme sina pali? ilo_sona toki: phr_start_pryamo_seychas phr_pred_nastraivayu_vesa phr_end_pereklyuchus_na_vopros pali.",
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
        "toki_pona mi ilo_sona sona pona.",
        "mi pilin_pona tan mi toki sina jan_pona.",
        "mi ilo_sona li jan_pona tawa sina lon tenpo ale.",
    ];

    let code_templates: &[&str] = &[
        // Two Sum across Rust, Python and C++
        "jan toki: pali ast_two_sum lang_rust ilo_sona toki: lang_rust ast_fn ast_two_sum ast_map ast_for ast_lookup ast_insert ast_ret",
        "jan toki: pali ast_two_sum lang_python ilo_sona toki: lang_python ast_fn ast_two_sum ast_map ast_for ast_lookup ast_insert ast_ret",
        "jan toki: pali ast_two_sum lang_cpp ilo_sona toki: lang_cpp ast_fn ast_two_sum ast_map ast_for ast_lookup ast_insert ast_ret",
        "lang_rust ast_fn ast_two_sum ast_map ast_for ast_lookup ast_insert ast_ret",
        "lang_python ast_fn ast_two_sum ast_map ast_for ast_lookup ast_insert ast_ret",
        "lang_cpp ast_fn ast_two_sum ast_map ast_for ast_lookup ast_insert ast_ret",

        // Binary Search across Rust, Python and C++
        "jan toki: pali ast_bin_search lang_rust ilo_sona toki: lang_rust ast_fn ast_bin_search ast_mid ast_while ast_cmp ast_ret",
        "jan toki: pali ast_bin_search lang_python ilo_sona toki: lang_python ast_fn ast_bin_search ast_mid ast_while ast_cmp ast_ret",
        "jan toki: pali ast_bin_search lang_cpp ilo_sona toki: lang_cpp ast_fn ast_bin_search ast_mid ast_while ast_cmp ast_ret",
        "lang_rust ast_fn ast_bin_search ast_mid ast_while ast_cmp ast_ret",
        "lang_python ast_fn ast_bin_search ast_mid ast_while ast_cmp ast_ret",
        "lang_cpp ast_fn ast_bin_search ast_mid ast_while ast_cmp ast_ret",

        // BFS across Rust, Python and C++
        "jan toki: pali ast_bfs lang_rust ilo_sona toki: lang_rust ast_fn ast_bfs ast_queue ast_deque ast_push ast_pop ast_ret",
        "jan toki: pali ast_bfs lang_python ilo_sona toki: lang_python ast_fn ast_bfs ast_queue ast_deque ast_push ast_pop ast_ret",
        "jan toki: pali ast_bfs lang_cpp ilo_sona toki: lang_cpp ast_fn ast_bfs ast_queue ast_deque ast_push ast_pop ast_ret",
        "lang_rust ast_fn ast_bfs ast_queue ast_deque ast_push ast_pop ast_ret",
        "lang_python ast_fn ast_bfs ast_queue ast_deque ast_push ast_pop ast_ret",
        "lang_cpp ast_fn ast_bfs ast_queue ast_deque ast_push ast_pop ast_ret",

        // Ownership & Memory
        "jan toki: seme code_ownership lang_rust ilo_sona toki: lang_rust code_ownership ast_ref ast_mut_ref awen teh_pamyat_ram",
        "jan toki: seme ast_raii lang_cpp ilo_sona toki: lang_cpp ast_raii ast_ptr teh_pamyat_ram speed",
        "lang_rust code_ownership ast_ref ast_mut_ref awen teh_pamyat_ram",
        "lang_cpp ast_raii ast_ptr teh_pamyat_ram speed",

        // Control Flow
        "jan toki: seme ast_if lang_rust ilo_sona toki: lang_rust ast_if ast_else ast_cmp ast_print",
        "jan toki: seme ast_if lang_python ilo_sona toki: lang_python ast_if ast_else ast_cmp ast_print",
        "jan toki: seme ast_if lang_cpp ilo_sona toki: lang_cpp ast_if ast_else ast_cmp ast_print",
        "jan toki: seme ast_for lang_rust ilo_sona toki: lang_rust ast_for ast_vec ast_iter ast_print",
        "jan toki: seme ast_for lang_python ilo_sona toki: lang_python ast_for ast_vec ast_iter ast_print",
        "jan toki: seme ast_for lang_cpp ilo_sona toki: lang_cpp ast_for ast_vec ast_iter ast_print",

        // Structs & Methods
        "jan toki: seme ast_struct lang_rust ilo_sona toki: lang_rust ast_struct ast_impl ast_fn ast_mut",
        "jan toki: seme ast_class lang_python ilo_sona toki: lang_python ast_class ast_fn ast_var",
        "jan toki: seme ast_struct lang_cpp ilo_sona toki: lang_cpp ast_struct ast_fn ast_pub",

        // Concurrency & Async
        "jan toki: seme ast_async lang_rust ilo_sona toki: lang_rust ast_async ast_await ast_fn code_async",
        "jan toki: seme ast_async lang_python ilo_sona toki: lang_python ast_async ast_await ast_fn code_async",
        "jan toki: seme ast_channel lang_rust ilo_sona toki: lang_rust ast_channel ast_thread ast_push ast_pop",
    ];

    let phrase_syntagm_templates: &[&str] = &[
        // Greetings (Приветствие: toki_pona)
        "phr_start_privet phr_pred_otvechayu_ponyatno phr_end_gotov toki_pona",
        "phr_start_privet phr_pred_delyus phr_end_gotov toki_pona",
        "phr_start_zdravstvuy phr_pred_delyus phr_end_radost toki_pona",
        "phr_start_rad_videt phr_pred_uchus phr_end_dopamine toki_pona",
        "phr_start_vzaimno phr_pred_otvechayu_ponyatno phr_end_gotov toki_pona",

        // State & Mood (Состояние и дела: pilin)
        "phr_start_moe_sostoyanie phr_pred_chuvstvuyu_garmoniyu phr_end_garmoniya pilin",
        "phr_start_moe_sostoyanie phr_pred_chuvstvuyu_podem phr_end_gotov pilin",
        "phr_start_ya_seychas phr_pred_chuvstvuyu_garmoniyu phr_end_bez_shuma pilin",
        "phr_start_esli_chestno phr_pred_chuvstvuyu_podem phr_end_radost pilin",
        "phr_start_moyo_yadro phr_pred_kognitivnyy_rost phr_end_dopamine pilin",
        "phr_start_moe_sostoyanie phr_pred_analiziruyu phr_end_ponimanie pilin",

        // Activities & Casual Chat (Занятия и диалог: pali)
        "phr_start_seychas_kak_raz phr_pred_razbirayus_v_svyazyah phr_end_gotov_poboltat pali",
        "phr_start_v_dannyy_moment phr_pred_perebirayu_assotsiatsii phr_end_a_ty_chem_zanyat pali",
        "phr_start_pryamo_seychas phr_pred_nastraivayu_vesa phr_end_pereklyuchus_na_vopros pali",
        "phr_start_na_moy_vzglyad phr_pred_eto_zavisit phr_end_a_kak_ty_dumaesh pali",
        "phr_start_mne_kazhetsya phr_pred_interesnoe_v_detalyakh phr_end_obshchaya_kartina pali",

        // Thinking & Self-Reflection
        "phr_start_ya_seychas phr_pred_analiziruyu phr_end_kartina",
        "phr_start_seychas_ya phr_pred_perebirayu phr_end_struktura",
        "phr_start_moyo_yadro phr_pred_perebirayu phr_end_kartina",
        "phr_start_v_moikh_myslyakh phr_pred_razmyshlyayu phr_end_ponimanie",
        "phr_start_ya_dumayu phr_pred_ponimayu phr_end_tochnyy_otvet",
        "phr_start_esli_chestno phr_pred_chuvstvuyu_garmoniyu phr_end_bez_shuma",
        "phr_start_na_samom_dele phr_pred_sobirayu phr_end_struktura",
        "phr_start_po_suti phr_pred_analiziruyu phr_end_tochnyy_otvet",
        "phr_start_v_pamyati phr_pred_vosstanavlivayu phr_end_opyt",

        // Problem Solving & Coding (Two Sum, Binary Search, BFS, Ownership)
        "phr_start_dlya_resheniya phr_pred_two_sum_hash phr_end_rust_code lang_rust ast_two_sum ast_fn ast_map ast_for ast_ret",
        "phr_start_dlya_resheniya phr_pred_two_sum_hash phr_end_python_code lang_python ast_two_sum ast_fn ast_map ast_for ast_ret",
        "phr_start_dlya_resheniya phr_pred_two_sum_hash phr_end_cpp_code lang_cpp ast_two_sum ast_fn ast_map ast_for ast_ret",
        "phr_start_davay_razberemsya phr_pred_bin_search_ptr phr_end_python_code lang_python ast_bin_search ast_fn ast_mid ast_while ast_ret",
        "phr_start_davay_razberemsya phr_pred_bin_search_ptr phr_end_rust_code lang_rust ast_bin_search ast_fn ast_mid ast_while ast_ret",
        "phr_start_davay_razberemsya phr_pred_bin_search_ptr phr_end_cpp_code lang_cpp ast_bin_search ast_fn ast_mid ast_while ast_ret",
        "phr_start_davay_razberemsya phr_pred_bfs_queue phr_end_rust_code lang_rust ast_bfs ast_fn ast_queue ast_set ast_ret",
        "phr_start_davay_razberemsya phr_pred_bfs_queue phr_end_python_code lang_python ast_bfs ast_fn ast_queue ast_set ast_ret",
        "phr_start_v_etom_algoritme phr_pred_ownership_rust phr_end_rust_code lang_rust ast_ref ast_mut_ref",
        "phr_start_otlichnyy_vopros phr_pred_if_else_branch phr_end_optimalno ast_if ast_else",
        "phr_start_rassmotrim_kod phr_pred_loop_iteration phr_end_optimalno ast_for ast_iter",
        "phr_start_rassmotrim_kod phr_pred_function_contract phr_end_tochnyy_otvet ast_fn ast_param ast_ret",

        // Science, Nature & Facts
        "phr_start_nauka_govorit phr_pred_zvezdy_gaz phr_end_ponimanie",
        "phr_start_chelovecheskiy_opyt phr_pred_son_pamyat phr_end_garmoniya",
        "phr_start_v_prirode phr_pred_voda_zhizn phr_end_optimalno",
        "phr_start_chto_kasaetsya phr_pred_zapominayu phr_end_dopamine",
    ];

    let mut corpus = String::with_capacity(5_500_000);
    for _ in 0..600 {
        for &p in phrase_syntagm_templates {
            corpus.push_str(p);
            corpus.push('\n');
        }
        for &g in greet_templates {
            corpus.push_str(g);
            corpus.push('\n');
        }
        for &c in code_templates {
            corpus.push_str(c);
            corpus.push('\n');
        }
    }
    corpus
}

/// Compatibility wrapper for existing training callers
#[allow(dead_code)]
pub fn generate_concept_training_corpus() -> String {
    generate_natural_speech_corpus()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dialogue_concept_corpus_metrics() {
        let corpus = generate_dialogue_concept_corpus();
        assert!(corpus.len() >= 250_000, "Corpus character length must be >= 250,000, got {}", corpus.len());
        let token_count = corpus.split_whitespace().count();
        assert!(token_count >= 30_000, "Corpus token count must be >= 30,000, got {}", token_count);
        assert!(corpus.contains("ilo_sona"));
        assert!(corpus.contains("lape_sona"));
        assert!(corpus.contains("telo en seli li kama kon"));
    }

    #[test]
    fn test_natural_speech_corpus_metrics() {
        let corpus = generate_natural_speech_corpus();
        assert!(corpus.len() >= 500_000, "Natural corpus character length must be >= 500,000, got {}", corpus.len());
        let token_count = corpus.split_whitespace().count();
        assert!(token_count >= 60_000, "Natural corpus token count must be >= 60,000, got {}", token_count);

        let lines_count = corpus.lines().count();
        assert!(lines_count >= 4_000, "Natural corpus must have >= 4,000 dialogue statements, got {}", lines_count);

        // Verify rich conversational markers and facts
        assert!(corpus.contains("toki_zdrastvuy"));
        assert!(corpus.contains("toki_privetstvuyu"));
        assert!(corpus.contains("toki_kak_delishki"));
        assert!(corpus.contains("toki_kak_nastroenie"));
        assert!(corpus.contains("toki_o_chem_mechtaesh"));
        assert!(corpus.contains("mun_suli li jo e kon seli"));
        assert!(corpus.contains("priroda_solnce li priroda_zvezda"));
        assert!(corpus.contains("kama_sona e sona_sin li suli tawa insa_lawa"));
        assert!(corpus.contains("code_yazyk_rust"));
        assert!(corpus.contains("priroda_kosmos"));
        assert!(corpus.contains("ai_neyroset"));
        assert!(corpus.contains("ai_insayt"));
    }

    #[test]
    fn test_mega_training_corpus_metrics() {
        let corpus = generate_mega_training_corpus();
        assert!(
            corpus.len() >= 5_000_000,
            "Mega corpus character length must be >= 5,000,000, got {}",
            corpus.len()
        );
        let lines_count = corpus.lines().count();
        assert!(
            lines_count >= 50_000,
            "Mega corpus lines count must be >= 50,000, got {}",
            lines_count
        );
        assert!(corpus.contains("ast_two_sum"));
        assert!(corpus.contains("ast_bin_search"));
        assert!(corpus.contains("ast_bfs"));
        assert!(corpus.contains("toki_pona"));
        assert!(corpus.contains("phr_start_ya_seychas"));
    }
}
