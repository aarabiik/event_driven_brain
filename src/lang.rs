#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pos {
    Noun,
    Verb,
    Adj,
    Adv,
    Prep,
    Conj,
    Pronoun,
    Particle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gender {
    Masc,
    Fem,
    Neut,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Number {
    Sing,
    Plur,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Case {
    Nom,
    Gen,
    Dat,
    Acc,
    Inst,
    Prep,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tense {
    Past,
    Pres,
    Fut,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Agreement {
    pub gender: Gender,
    pub number: Number,
    pub person: u8, // 1, 2, 3
}

impl Default for Agreement {
    fn default() -> Self {
        Self {
            gender: Gender::Masc,
            number: Number::Sing,
            person: 3,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MorphTarget {
    pub case: Case,
    pub number: Number,
    pub gender: Gender,
    pub tense: Tense,
    pub person: u8,
}

impl Default for MorphTarget {
    fn default() -> Self {
        Self {
            case: Case::Nom,
            number: Number::Sing,
            gender: Gender::Masc,
            tense: Tense::Pres,
            person: 3,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Slot {
    NpNom,
    Vp,
    NpAcc,
    Pp,
    Advp,
    Definition,
    End,
}

#[derive(Debug, Clone)]
pub struct SlotAutomaton {
    pub current: Slot,
    pub pending_prep_case: Option<Case>,
    pub agreement: Agreement,
    pub steps: usize,
}

impl Default for SlotAutomaton {
    fn default() -> Self {
        Self::new()
    }
}

impl SlotAutomaton {
    pub fn new() -> Self {
        Self {
            current: Slot::NpNom,
            pending_prep_case: None,
            agreement: Agreement::default(),
            steps: 0,
        }
    }

    pub fn from_chunk_label(label: &str) -> Slot {
        if label.starts_with("abstract_chunk_") {
            let num: usize = label
                .trim_start_matches("abstract_chunk_")
                .parse()
                .unwrap_or(0);
            match num % 6 {
                0 => Slot::NpNom,
                1 => Slot::Vp,
                2 => Slot::NpAcc,
                3 => Slot::Pp,
                4 => Slot::Advp,
                _ => Slot::Definition,
            }
        } else {
            Slot::NpNom
        }
    }

    pub fn slot_fit(&self, pos: Pos) -> f32 {
        match (self.current, pos) {
            (Slot::NpNom, Pos::Noun | Pos::Pronoun | Pos::Adj) => 1.0,
            (Slot::Vp, Pos::Verb | Pos::Adv) => 1.0,
            (Slot::NpAcc, Pos::Noun | Pos::Pronoun | Pos::Adj) => 1.0,
            (Slot::Pp, Pos::Prep) => 1.0,
            (Slot::Pp, Pos::Noun | Pos::Adj) if self.pending_prep_case.is_some() => 1.0,
            (Slot::Advp, Pos::Adv | Pos::Particle) => 1.0,
            (Slot::Definition, Pos::Noun | Pos::Adj) => 0.9,
            (_, Pos::Conj) => 0.5,
            _ => 0.15,
        }
    }

    pub fn target_for_pos(&self, pos: Pos) -> MorphTarget {
        let case = if let Some(c) = self.pending_prep_case {
            c
        } else {
            match self.current {
                Slot::NpNom | Slot::Definition => Case::Nom,
                Slot::NpAcc => Case::Acc,
                Slot::Pp => Case::Prep,
                _ => Case::Nom,
            }
        };
        MorphTarget {
            case,
            number: self.agreement.number,
            gender: self.agreement.gender,
            tense: Tense::Pres,
            person: self.agreement.person,
        }
    }

    pub fn advance(&mut self, pos: Pos, lemma: &str, gender: Gender, number: Number) {
        self.steps += 1;
        if self.current == Slot::NpNom && matches!(pos, Pos::Noun | Pos::Pronoun) {
            self.agreement.gender = gender;
            self.agreement.number = number;
            self.agreement.person = match lemma.to_lowercase().as_str() {
                "я" => 1,
                "ты" => 2,
                "мы" => {
                    self.agreement.number = Number::Plur;
                    1
                }
                "вы" => {
                    self.agreement.number = Number::Plur;
                    2
                }
                "они" => {
                    self.agreement.number = Number::Plur;
                    3
                }
                _ => 3,
            };
        }

        if pos == Pos::Prep {
            self.pending_prep_case = Some(MorphEngine::prep_case(lemma));
            self.current = Slot::Pp;
            return;
        }

        if self.pending_prep_case.is_some() && matches!(pos, Pos::Noun | Pos::Pronoun) {
            self.pending_prep_case = None;
            self.current = Slot::Advp;
            return;
        }

        self.current = match (self.current, pos) {
            (Slot::NpNom, Pos::Noun | Pos::Pronoun) => Slot::Vp,
            (Slot::NpNom, Pos::Adj) => Slot::NpNom,
            (Slot::Vp, Pos::Verb) => Slot::NpAcc,
            (Slot::Vp, Pos::Adv) => Slot::Vp,
            (Slot::NpAcc, Pos::Noun | Pos::Pronoun) => Slot::Pp,
            (Slot::NpAcc, Pos::Adj) => Slot::NpAcc,
            (Slot::Pp, _) => Slot::Advp,
            (Slot::Advp, _) => Slot::End,
            (Slot::Definition, _) => Slot::End,
            (Slot::End, _) => Slot::NpNom,
            _ => Slot::Vp,
        };
    }
}

pub struct MorphEngine;

impl MorphEngine {
    pub fn lemmatize(word: &str) -> String {
        let lower = word.trim().to_lowercase();
        if lower.chars().count() <= 3 {
            return lower;
        }
        for suf in [
            "иями", "ями", "ами", "ого", "его", "ому", "ему", "ыми", "ими", "ая", "яя", "ое",
            "ее", "ые", "ие", "ой", "ей", "ом", "ем", "ую", "юю", "ов", "ев", "ах", "ях",
        ] {
            if lower.ends_with(suf) && lower.len() > suf.len() + 2 {
                return lower[..lower.len() - suf.len()].to_string();
            }
        }
        lower
    }

    pub fn prep_case(prep: &str) -> Case {
        match prep.to_lowercase().as_str() {
            "в" | "на" | "о" | "об" | "при" => Case::Prep,
            "с" | "со" | "под" | "над" | "между" | "перед" => Case::Inst,
            "к" | "ко" | "по" => Case::Dat,
            "из" | "от" | "до" | "у" | "без" | "для" | "около" => Case::Gen,
            "про" | "через" | "за" => Case::Acc,
            _ => Case::Gen,
        }
    }

    pub fn analyze(word: &str) -> (Pos, Gender, Number) {
        let lower = word.trim().to_lowercase();
        if lower.is_empty() {
            return (Pos::Noun, Gender::Masc, Number::Sing);
        }

        match lower.as_str() {
            "я" | "ты" | "он" | "она" | "оно" | "мы" | "вы" | "они" | "себя" | "это" | "то"
            | "его" | "него" | "её" | "ее" | "неё" | "нее" | "их" | "них" | "ним" | "ней"
            | "нём" | "нем" | "им" | "ими" | "тем" | "том" | "того" | "этого" | "этом"
            | "этой" | "этих" | "этими" | "этот" | "эта" | "эти" | "чего" | "чему" | "кого"
            | "кому" | "кто" | "тебя" | "тебе" | "меня" | "мне" | "нам" | "нами" | "вам"
            | "вами" | "себе" | "собой" | "такой" | "таким" | "таких" | "свой" | "своя"
            | "своё" | "свое" | "свои" | "своих" | "своим" | "своей" | "своем" | "своём"
            | "который" | "которая" | "которое" | "которые" | "все" | "всё" => {
                let g = if matches!(lower.as_str(), "она" | "её" | "ее" | "неё" | "нее" | "ней" | "эта" | "этой" | "которая" | "своя" | "своей") {
                    Gender::Fem
                } else if matches!(lower.as_str(), "оно" | "это" | "то" | "которое" | "всё" | "своё" | "свое") {
                    Gender::Neut
                } else {
                    Gender::Masc
                };
                let n = if matches!(lower.as_str(), "мы" | "вы" | "они" | "их" | "них" | "ими" | "эти" | "этих" | "этими" | "которые" | "все" | "свои" | "своих" | "таких") {
                    Number::Plur
                } else {
                    Number::Sing
                };
                return (Pos::Pronoun, g, n);
            }
            "в" | "во" | "на" | "с" | "со" | "из" | "для" | "о" | "об" | "к" | "ко" | "по" | "от"
            | "до" | "у" | "без" | "под" | "над" | "через" | "про" | "при" | "за" | "против"
            | "между" | "среди" | "кроме" | "около" | "после" | "перед" | "вокруг" | "внутри"
            | "вне" | "сквозь" | "вместо" | "благодаря" | "согласно" | "вопреки" | "ради"
            | "вдоль" | "близ" | "путём" => {
                return (Pos::Prep, Gender::Masc, Number::Sing);
            }
            "и" | "а" | "но" | "или" | "что" | "чтобы" | "если" | "как" | "когда"
            | "однако" | "также" | "поэтому" | "потому" | "затем" | "причем" | "хотя" | "либо" => {
                return (Pos::Conj, Gender::Masc, Number::Sing);
            }
            "не" | "ни" | "ли" | "бы" | "же" | "вот" | "да" | "нет" | "лишь" | "только"
            | "уже" | "ещё" | "еще" | "даже" | "более" | "менее" | "очень" | "всегда"
            | "почти" | "здесь" | "там" | "тогда" | "например" | "конечно" | "помимо" | "так"
            | "тоже" | "ведь" => {
                return (Pos::Particle, Gender::Masc, Number::Sing);
            }
            _ => {}
        }

        if matches!(
            lower.as_str(),
            "память" | "сеть" | "часть" | "область" | "скорость" | "связь" | "мысль"
        ) {
            return (Pos::Noun, Gender::Fem, Number::Sing);
        }

        if lower == "третье" || lower == "последнее" || lower == "среднее" || lower == "внешнее" || lower == "внутреннее" {
            return (Pos::Adj, Gender::Neut, Number::Sing);
        }

        if lower.ends_with("ание")
            || lower.ends_with("ение")
            || lower.ends_with("яние")
            || lower.ends_with("оние")
            || lower.ends_with("иние")
            || lower.ends_with("уние")
            || lower.ends_with("тие")
            || lower.ends_with("вие")
            || lower.ends_with("рие")
            || lower.ends_with("дие")
            || lower.ends_with("жие")
            || lower.ends_with("лие")
            || lower.ends_with("мие")
        {
            return (Pos::Noun, Gender::Neut, Number::Sing);
        }

        if lower.ends_with("ться")
            || lower.ends_with("тись")
            || lower.ends_with("ать")
            || lower.ends_with("ять")
            || lower.ends_with("еть")
            || lower.ends_with("ить")
            || lower.ends_with("уть")
            || lower.ends_with("ыть")
            || lower.ends_with("ет")
            || lower.ends_with("ит")
            || lower.ends_with("ут")
            || lower.ends_with("ют")
            || lower.ends_with("ает")
            || lower.ends_with("яет")
        {
            return (Pos::Verb, Gender::Masc, Number::Sing);
        }

        if lower.ends_with("ый")
            || lower.ends_with("ий")
            || lower.ends_with("ой")
            || lower.ends_with("ей")
            || lower.ends_with("ая")
            || lower.ends_with("яя")
            || lower.ends_with("ое")
            || lower.ends_with("ее")
            || lower.ends_with("ые")
            || lower.ends_with("ие")
            || lower.ends_with("ых")
            || lower.ends_with("их")
            || lower.ends_with("ым")
            || lower.ends_with("им")
            || lower.ends_with("ого")
            || lower.ends_with("его")
            || lower.ends_with("ому")
            || lower.ends_with("ему")
            || lower.ends_with("ую")
            || lower.ends_with("юю")
            || lower.ends_with("ыми")
            || lower.ends_with("ими")
        {
            // Отсекаем частые существительные на -ой/-ей/-ие/-ье/-ая (земной -> adj, а "жизнью"/"водой"/"стороной" -> noun)
            let is_noun_inst = lower.ends_with("омой")
                || lower.ends_with("амой")
                || lower.ends_with("икой")
                || lower.ends_with("ией")
                || lower.ends_with("цией")
                || lower.ends_with("зией")
                || lower.ends_with("нией")
                || lower.ends_with("роной")
                || lower.ends_with("водой");
            if is_noun_inst {
                return (Pos::Noun, Gender::Fem, Number::Sing);
            }
            let g = if lower.ends_with("ая") || lower.ends_with("яя") || lower.ends_with("ую") || lower.ends_with("юю") {
                Gender::Fem
            } else if lower.ends_with("ое") || lower.ends_with("ее") {
                Gender::Neut
            } else {
                Gender::Masc
            };
            let n = if lower.ends_with("ые")
                || lower.ends_with("ие")
                || lower.ends_with("ых")
                || lower.ends_with("их")
                || lower.ends_with("ыми")
                || lower.ends_with("ими")
            {
                Number::Plur
            } else {
                Number::Sing
            };
            return (Pos::Adj, g, n);
        }

        if lower.ends_with("о") && lower.len() > 4 && !lower.ends_with("ство") && !lower.ends_with("ко") {
            return (Pos::Adv, Gender::Neut, Number::Sing);
        }

        if lower.ends_with("ов") || lower.ends_with("ев") || lower.ends_with("ах") || lower.ends_with("ях") || lower.ends_with("ами") || lower.ends_with("ями") {
            return (Pos::Noun, Gender::Masc, Number::Plur);
        }
        if lower.ends_with("ии")
            || lower.ends_with("ости")
            || lower.ends_with("ести")
            || lower.ends_with("асти")
            || lower.ends_with("ции")
            || lower.ends_with("зии")
            || lower.ends_with("сии")
            || lower.ends_with("ти")
            || lower.ends_with("си")
        {
            return (Pos::Noun, Gender::Fem, Number::Sing);
        }
        if lower.ends_with("ова") || lower.ends_with("ева") || lower.ends_with("орода") || lower.ends_with("ерега") || lower.ends_with("лаза") {
            return (Pos::Noun, Gender::Masc, Number::Plur);
        }
        if lower.ends_with('а') || lower.ends_with('я') {
            return (Pos::Noun, Gender::Fem, Number::Sing);
        }
        if lower.ends_with('о') || lower.ends_with('е') {
            return (Pos::Noun, Gender::Neut, Number::Sing);
        }
        if lower.ends_with('ы') || lower.ends_with('и') {
            if lower.ends_with("ки") || lower.ends_with("ги") || lower.ends_with("хи") || lower.ends_with("ты") || lower.ends_with("ды") {
                return (Pos::Noun, Gender::Fem, Number::Sing);
            }
            return (Pos::Noun, Gender::Masc, Number::Plur);
        }

        (Pos::Noun, Gender::Masc, Number::Sing)
    }

    /// Честная падежно-родовая проверка согласования Adj + Noun (включая косвенные падежи).
    pub fn adj_noun_agree(adj: &str, noun: &str) -> bool {
        let a = adj.to_lowercase();
        let n = noun.to_lowercase();
        // Множественное число прилагательного (-ые, -ие, -ых, -их, -ым, -им, -ыми, -ими)
        if a.ends_with("ые") || a.ends_with("ие") || a.ends_with("ых") || a.ends_with("их") || a.ends_with("ыми") || a.ends_with("ими") {
            return n.ends_with('ы') || n.ends_with('и') || n.ends_with("ов") || n.ends_with("ев") || n.ends_with("ей")
                || n.ends_with("ах") || n.ends_with("ях") || n.ends_with("ами") || n.ends_with("ями")
                || n.ends_with('а') || n.ends_with('я') || n.ends_with("ок") || n.ends_with("ек")
                || n.chars().last().map(|c| !matches!(c, 'а' | 'я' | 'о' | 'е' | 'у' | 'ю')).unwrap_or(false);
        }
        if a.ends_with("ым") || a.ends_with("им") {
            // может быть мн.ч. дат.п. ИЛИ ед.ч. тв.п. муж/ср
            return n.ends_with("ам") || n.ends_with("ям") || n.ends_with("ом") || n.ends_with("ем") || n.ends_with('м') || n.ends_with('и') || n.ends_with('ы');
        }
        // Женский род прилагательного (-ая, -яя, -ую, -юю, -ой, -ей)
        if a.ends_with("ая") || a.ends_with("яя") {
            return n.ends_with('а') || n.ends_with('я') || n.ends_with('ь');
        }
        if a.ends_with("ую") || a.ends_with("юю") {
            return n.ends_with('у') || n.ends_with('ю') || n.ends_with('ь');
        }
        if a.ends_with("ой") || a.ends_with("ей") {
            // Женский род косвенных падежей ИЛИ мужской именительный (-ой)
            return n.ends_with('а') || n.ends_with('я') || n.ends_with('и') || n.ends_with('е')
                || n.ends_with("ой") || n.ends_with("ей") || n.ends_with("ью") || n.ends_with('ь')
                || n.chars().last().map(|c| !matches!(c, 'о')).unwrap_or(true);
        }
        // Мужской/средний косвенный (-ого, -его, -ому, -ему, -ом, -ем)
        if a.ends_with("ого") || a.ends_with("его") || a.ends_with("ому") || a.ends_with("ему") || a.ends_with("ом") || a.ends_with("ем") {
            return !n.ends_with("ые") && !n.ends_with("ие");
        }
        // Средний род им./вин. (-ое, -ее, "третье")
        if a.ends_with("ое") || a.ends_with("ее") || a == "третье" {
            return n.ends_with('о') || n.ends_with('е') || n.ends_with("мя");
        }
        // Мужской род им./вин. (-ый, -ий)
        if a.ends_with("ый") || a.ends_with("ий") {
            let (np, ng, nn) = Self::analyze(&n);
            return np == Pos::Noun && ng == Gender::Masc && nn == Number::Sing;
        }
        true
    }

    pub fn inflect(lemma: &str, pos: Pos, target: &MorphTarget) -> String {
        let lower = lemma.trim().to_lowercase();
        if lower.is_empty() {
            return String::new();
        }
        match pos {
            Pos::Prep | Pos::Conj | Pos::Particle | Pos::Adv => lower,
            Pos::Pronoun => Self::inflect_pronoun(&lower, target.case),
            Pos::Noun => Self::inflect_noun(&lower, target),
            Pos::Adj => Self::inflect_adj(&lower, target),
            Pos::Verb => Self::inflect_verb(&lower, target),
        }
    }

    fn inflect_pronoun(lemma: &str, case: Case) -> String {
        match (lemma, case) {
            ("я", Case::Nom) => "я".into(),
            ("я", Case::Gen | Case::Acc) => "меня".into(),
            ("я", Case::Dat | Case::Prep) => "мне".into(),
            ("я", Case::Inst) => "мной".into(),
            ("ты", Case::Nom) => "ты".into(),
            ("ты", Case::Gen | Case::Acc) => "тебя".into(),
            ("ты", Case::Dat | Case::Prep) => "тебе".into(),
            ("ты", Case::Inst) => "тобой".into(),
            ("он", Case::Nom) => "он".into(),
            ("он", Case::Gen | Case::Acc) => "его".into(),
            ("он", Case::Dat) => "ему".into(),
            ("он", Case::Inst) => "им".into(),
            ("он", Case::Prep) => "нём".into(),
            ("она", Case::Nom) => "она".into(),
            ("она", Case::Gen | Case::Acc) => "её".into(),
            ("она", Case::Dat | Case::Prep) => "ей".into(),
            ("она", Case::Inst) => "ей".into(),
            ("мы", Case::Nom) => "мы".into(),
            ("мы", Case::Gen | Case::Acc | Case::Prep) => "нас".into(),
            ("мы", Case::Dat) => "нам".into(),
            ("мы", Case::Inst) => "нами".into(),
            _ => lemma.to_string(),
        }
    }

    fn inflect_noun(lemma: &str, target: &MorphTarget) -> String {
        // Не уродуем уже склонённые словоформы из корпуса и иностранные слова
        if !lemma.chars().all(|c| ('а'..='я').contains(&c) || c == 'ё' || c == '-')
            || lemma.ends_with("ом")
            || lemma.ends_with("ем")
            || lemma.ends_with("ов")
            || lemma.ends_with("ев")
            || lemma.ends_with("ах")
            || lemma.ends_with("ях")
            || lemma.ends_with("ами")
            || lemma.ends_with("ями")
            || lemma.ends_with("ой")
            || lemma.ends_with("ей")
            || lemma.ends_with("ии")
            || lemma.ends_with("ия")
            || lemma.ends_with("ы")
            || lemma.ends_with("и")
            || lemma.ends_with("у")
            || lemma.ends_with("ю")
            || lemma.ends_with("е")
        {
            return lemma.to_string();
        }
        if target.number == Number::Plur {
            if target.case == Case::Nom || target.case == Case::Acc {
                if lemma.ends_with('а') {
                    return format!("{}ы", &lemma[..lemma.len() - 'а'.len_utf8()]);
                } else if lemma.ends_with('я') {
                    return format!("{}и", &lemma[..lemma.len() - 'я'.len_utf8()]);
                } else if lemma.ends_with('о') {
                    return format!("{}а", &lemma[..lemma.len() - 'о'.len_utf8()]);
                } else if !lemma.ends_with('ы') && !lemma.ends_with('и') {
                    return format!("{}ы", lemma);
                }
            }
            return lemma.to_string();
        }

        if lemma.ends_with('а') {
            let stem = &lemma[..lemma.len() - 'а'.len_utf8()];
            return match target.case {
                Case::Nom => lemma.to_string(),
                Case::Gen => format!("{}ы", stem),
                Case::Dat | Case::Prep => format!("{}е", stem),
                Case::Acc => format!("{}у", stem),
                Case::Inst => format!("{}ой", stem),
            };
        }
        if lemma.ends_with('я') {
            let stem = &lemma[..lemma.len() - 'я'.len_utf8()];
            return match target.case {
                Case::Nom => lemma.to_string(),
                Case::Gen => format!("{}и", stem),
                Case::Dat | Case::Prep => format!("{}е", stem),
                Case::Acc => format!("{}ю", stem),
                Case::Inst => format!("{}ей", stem),
            };
        }
        if lemma.ends_with('о') {
            let stem = &lemma[..lemma.len() - 'о'.len_utf8()];
            return match target.case {
                Case::Nom | Case::Acc => lemma.to_string(),
                Case::Gen => format!("{}а", stem),
                Case::Dat => format!("{}у", stem),
                Case::Inst => format!("{}ом", stem),
                Case::Prep => format!("{}е", stem),
            };
        }
        if lemma.ends_with('е') {
            let stem = &lemma[..lemma.len() - 'е'.len_utf8()];
            return match target.case {
                Case::Nom | Case::Acc => lemma.to_string(),
                Case::Gen => format!("{}я", stem),
                Case::Dat => format!("{}ю", stem),
                Case::Inst => format!("{}ем", stem),
                Case::Prep => format!("{}е", stem),
            };
        }

        if lemma.ends_with('ь') {
            let stem = &lemma[..lemma.len() - 'ь'.len_utf8()];
            return match target.case {
                Case::Nom | Case::Acc => lemma.to_string(),
                Case::Gen | Case::Dat | Case::Prep => format!("{}и", stem),
                Case::Inst => format!("{}ю", lemma),
            };
        }

        // Мужской род на согласный
        match target.case {
            Case::Nom | Case::Acc => lemma.to_string(),
            Case::Gen => format!("{}а", lemma),
            Case::Dat => format!("{}у", lemma),
            Case::Inst => format!("{}ом", lemma),
            Case::Prep => format!("{}е", lemma),
        }
    }

    fn inflect_adj(lemma: &str, target: &MorphTarget) -> String {
        let is_base = lemma.ends_with("ый")
            || lemma.ends_with("ий")
            || lemma.ends_with("ой")
            || lemma.ends_with("ая")
            || lemma.ends_with("яя")
            || lemma.ends_with("ое")
            || lemma.ends_with("ее");
        if !is_base {
            return lemma.to_string();
        }
        let stem = {
            let mut chars = lemma.chars();
            chars.next_back();
            chars.next_back();
            chars.as_str()
        };
        let last_ch = stem.chars().last().unwrap_or(' ');
        let soft_7 = matches!(last_ch, 'г' | 'к' | 'х' | 'ж' | 'ш' | 'щ' | 'ч');
        let y_or_i = if soft_7 { "и" } else { "ы" };

        if target.number == Number::Plur {
            return match target.case {
                Case::Nom | Case::Acc => format!("{}{}е", stem, y_or_i),
                Case::Gen | Case::Prep => format!("{}{}х", stem, y_or_i),
                Case::Dat => format!("{}{}м", stem, y_or_i),
                Case::Inst => format!("{}{}ми", stem, y_or_i),
            };
        }

        match target.gender {
            Gender::Fem => match target.case {
                Case::Nom => format!("{}ая", stem),
                Case::Acc => format!("{}ую", stem),
                Case::Gen | Case::Dat | Case::Inst | Case::Prep => format!("{}ой", stem),
            },
            Gender::Neut => match target.case {
                Case::Nom | Case::Acc => format!("{}ое", stem),
                Case::Gen => format!("{}ого", stem),
                Case::Dat => format!("{}ому", stem),
                Case::Inst => format!("{}{}м", stem, y_or_i),
                Case::Prep => format!("{}ом", stem),
            },
            Gender::Masc => match target.case {
                Case::Nom | Case::Acc => format!("{}{}й", stem, y_or_i),
                Case::Gen => format!("{}ого", stem),
                Case::Dat => format!("{}ому", stem),
                Case::Inst => format!("{}{}м", stem, y_or_i),
                Case::Prep => format!("{}ом", stem),
            },
        }
    }

    fn inflect_verb(lemma: &str, target: &MorphTarget) -> String {
        let is_inf_it = lemma.ends_with("ить");
        let is_inf_at = lemma.ends_with("ать") || lemma.ends_with("ять") || lemma.ends_with("еть");
        if !is_inf_it && !is_inf_at {
            return lemma.to_string();
        }

        let mut chars = lemma.chars();
        chars.next_back(); // ь
        chars.next_back(); // т
        let stem_with_vowel = chars.as_str(); // e.g. "дела", "говор" -> wait: "говори"
        let mut chars2 = stem_with_vowel.chars();
        chars2.next_back();
        let stem = chars2.as_str();

        if target.tense == Tense::Past {
            return match (target.number, target.gender) {
                (Number::Plur, _) => format!("{}ли", stem_with_vowel),
                (Number::Sing, Gender::Fem) => format!("{}ла", stem_with_vowel),
                (Number::Sing, Gender::Neut) => format!("{}ло", stem_with_vowel),
                (Number::Sing, Gender::Masc) => format!("{}л", stem_with_vowel),
            };
        }

        if is_inf_it {
            match (target.number, target.person) {
                (Number::Sing, 1) => format!("{}ю", stem),
                (Number::Sing, 2) => format!("{}ишь", stem),
                (Number::Sing, _) => format!("{}ит", stem),
                (Number::Plur, 1) => format!("{}им", stem),
                (Number::Plur, 2) => format!("{}ите", stem),
                (Number::Plur, _) => format!("{}ят", stem),
            }
        } else {
            match (target.number, target.person) {
                (Number::Sing, 1) => format!("{}ю", stem_with_vowel),
                (Number::Sing, 2) => format!("{}ешь", stem_with_vowel),
                (Number::Sing, _) => format!("{}ет", stem_with_vowel),
                (Number::Plur, 1) => format!("{}ем", stem_with_vowel),
                (Number::Plur, 2) => format!("{}ете", stem_with_vowel),
                (Number::Plur, _) => format!("{}ют", stem_with_vowel),
            }
        }
    }

    pub fn realize_phrase(words: &[&str]) -> String {
        let mut automaton = SlotAutomaton::new();
        let mut out = Vec::with_capacity(words.len());

        for &w in words {
            let (pos, gender, number) = Self::analyze(w);
            let target = automaton.target_for_pos(pos);
            let inflected = Self::inflect(w, pos, &target);
            if !inflected.is_empty() {
                out.push(inflected);
            }
            automaton.advance(pos, w, gender, number);
        }

        let mut joined = out.join(" ");
        // Капитализация первой кириллической буквы
        let mut chars = joined.chars();
        if let Some(first_c) = chars.next() {
            let rest: String = chars.collect();
            joined = format!("{}{}", first_c.to_uppercase(), rest);
        }
        if !joined.is_empty() && !joined.ends_with('.') && !joined.ends_with('!') && !joined.ends_with('?') {
            joined.push('.');
        }
        joined
    }
}

#[derive(Debug, Clone, Default)]
pub struct NgramModel {
    pub unigrams: std::collections::HashMap<String, u32>,
    pub bigrams: std::collections::HashMap<(String, String), u32>,
    pub trigrams: std::collections::HashMap<(String, String, String), u32>,
    pub quadgrams: std::collections::HashMap<(String, String, String, String), u32>,
    pub total_tokens: u64,
}

impl NgramModel {
    #[inline]
    pub fn is_valid_token(s: &str) -> bool {
        s.chars().count() >= 2
            || matches!(s, "в" | "с" | "к" | "о" | "у" | "и" | "а" | "я")
    }

    pub fn from_lines<'a, I: Iterator<Item = &'a str>>(lines: I) -> Self {
        let mut m = Self::default();
        for line in lines {
            let clean_line = if line.contains('\u{0301}') {
                line.replace('\u{0301}', "")
            } else {
                String::new()
            };
            let src = if clean_line.is_empty() { line } else { clean_line.as_str() };
            let toks: Vec<String> = src
                .to_lowercase()
                .split(|c: char| !c.is_alphanumeric() && c != '_')
                .filter(|s| Self::is_valid_token(s))
                .map(|s| s.to_string())
                .collect();
            for i in 0..toks.len() {
                *m.unigrams.entry(toks[i].clone()).or_insert(0) += 1;
                m.total_tokens += 1;
                if i + 1 < toks.len() {
                    *m.bigrams.entry((toks[i].clone(), toks[i + 1].clone())).or_insert(0) += 1;
                }
                if i + 2 < toks.len() {
                    *m.trigrams
                        .entry((toks[i].clone(), toks[i + 1].clone(), toks[i + 2].clone()))
                        .or_insert(0) += 1;
                }
                if i + 3 < toks.len() {
                    *m.quadgrams
                        .entry((
                            toks[i].clone(),
                            toks[i + 1].clone(),
                            toks[i + 2].clone(),
                            toks[i + 3].clone(),
                        ))
                        .or_insert(0) += 1;
                }
            }
        }
        m
    }

    #[inline]
    pub fn score_next_with_prev3(
        &self,
        prev3: Option<&str>,
        prev2: Option<&str>,
        prev1: Option<&str>,
        next: &str,
    ) -> f32 {
        let n_low = next.to_lowercase();
        let c_next = *self.unigrams.get(&n_low).unwrap_or(&0) as f32;
        let total = (self.total_tokens as f32).max(1.0);
        let p_next = (c_next + 1.0) / (total + 1000.0);

        let mut score = 0.0f32;
        if let (Some(p3), Some(p2), Some(p1)) = (prev3, prev2, prev1) {
            if let Some(&c4) = self.quadgrams.get(&(
                p3.to_lowercase(),
                p2.to_lowercase(),
                p1.to_lowercase(),
                n_low.clone(),
            )) {
                score += (c4 as f32 + 1.0).ln() * 3.2 + 4.5;
            }
        }
        if let (Some(p2), Some(p1)) = (prev2, prev1) {
            if let Some(&c3) = self.trigrams.get(&(p2.to_lowercase(), p1.to_lowercase(), n_low.clone())) {
                let c2_ctx = *self.bigrams.get(&(p2.to_lowercase(), p1.to_lowercase())).unwrap_or(&1) as f32;
                let p_cond = (c3 as f32 + 0.1) / (c2_ctx + 1.0);
                score += (p_cond.ln() + 8.0).max(0.5) * 2.4 - p_next.ln().abs() * 0.04;
            }
        }
        if let Some(p1) = prev1 {
            let p1_low = p1.to_lowercase();
            if let Some(&c2) = self.bigrams.get(&(p1_low.clone(), n_low)) {
                let c1_ctx = *self.unigrams.get(&p1_low).unwrap_or(&1) as f32;
                let p_cond = (c2 as f32 + 0.1) / (c1_ctx + 1.0);
                score += (p_cond.ln() + 8.0).max(0.2) * 1.2 - p_next.ln().abs() * 0.05;
            }
        }
        score
    }

    #[inline]
    pub fn score_next(&self, prev2: Option<&str>, prev1: Option<&str>, next: &str) -> f32 {
        self.score_next_with_prev3(None, prev2, prev1, next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_noun_and_adj_inflection() {
        let target_fem_acc = MorphTarget {
            case: Case::Acc,
            number: Number::Sing,
            gender: Gender::Fem,
            tense: Tense::Pres,
            person: 3,
        };
        assert_eq!(MorphEngine::inflect("система", Pos::Noun, &target_fem_acc), "систему");
        assert_eq!(MorphEngine::inflect("новый", Pos::Adj, &target_fem_acc), "новую");

        let target_masc_prep = MorphTarget {
            case: Case::Prep,
            number: Number::Sing,
            gender: Gender::Masc,
            tense: Tense::Pres,
            person: 3,
        };
        assert_eq!(MorphEngine::inflect("код", Pos::Noun, &target_masc_prep), "коде");
    }

    #[test]
    fn test_verb_conjugation_and_agreement() {
        let target_1sg = MorphTarget {
            case: Case::Nom,
            number: Number::Sing,
            gender: Gender::Masc,
            tense: Tense::Pres,
            person: 1,
        };
        assert_eq!(MorphEngine::inflect("делать", Pos::Verb, &target_1sg), "делаю");
        assert_eq!(MorphEngine::inflect("говорить", Pos::Verb, &target_1sg), "говорю");

        let target_past_fem = MorphTarget {
            case: Case::Nom,
            number: Number::Sing,
            gender: Gender::Fem,
            tense: Tense::Past,
            person: 3,
        };
        assert_eq!(MorphEngine::inflect("создать", Pos::Verb, &target_past_fem), "создала");
    }

    #[test]
    fn test_realize_phrase_without_phr_templates() {
        let phrase = MorphEngine::realize_phrase(&["я", "делать", "новый", "система"]);
        assert_eq!(phrase, "Я делаю новый систему.");

        let phrase_prep = MorphEngine::realize_phrase(&["система", "работать", "в", "память"]);
        assert_eq!(phrase_prep, "Система работает в памяти.");
    }
}
