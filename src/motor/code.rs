use crate::code::{render_program, validate_syntax, CodeDecoder, CodeValidation};
use crate::sensory::CodeIntent;

/// Синтезирует код через Pushdown AST-декодер, мульти-языковой принтер и синтаксический автокритик.
pub fn synthesize_validated_code(intent: &CodeIntent) -> (String, CodeValidation) {
    let prog = CodeDecoder::decode(&intent.ast_hints, &intent.identifiers);
    let rendered = render_program(&prog, intent.lang);
    let validation = validate_syntax(&rendered, intent.lang);
    (rendered, validation)
}
