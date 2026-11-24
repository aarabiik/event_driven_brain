use std::collections::HashSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetLang {
    Python,
    Rust,
    Cpp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IrType {
    Int,
    Float,
    Str,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Ident(String),
    IntLit(i64),
    FloatLit(f64),
    StrLit(String),
    BinOp {
        op: &'static str,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Call {
        callee: String,
        args: Vec<Expr>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum Stmt {
    FnDef {
        name: String,
        params: Vec<(String, IrType)>,
        ret_type: IrType,
        body: Vec<Stmt>,
    },
    VarDecl {
        name: String,
        ty: IrType,
        init: Expr,
    },
    Assign {
        target: String,
        value: Expr,
    },
    If {
        cond: Expr,
        then_body: Vec<Stmt>,
        else_body: Vec<Stmt>,
    },
    ForRange {
        var: String,
        start: Expr,
        end: Expr,
        body: Vec<Stmt>,
    },
    While {
        cond: Expr,
        body: Vec<Stmt>,
    },
    Return {
        value: Expr,
    },
    ExprStmt(Expr),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Program {
    pub items: Vec<Stmt>,
}

#[derive(Debug, Clone)]
pub struct CodeValidation {
    pub is_valid: bool,
    pub score: f32,
    pub error: Option<String>,
}

pub struct CodeDecoder;

impl CodeDecoder {
    /// Pushdown-автомат построения MiniIr (Program) с проверкой области видимости (scope).
    pub fn decode(ast_hints: &[String], identifiers: &[String]) -> Program {
        let mut scope: HashSet<String> = HashSet::new();
        let fn_name = identifiers
            .first()
            .cloned()
            .unwrap_or_else(|| "solve".to_string());
        let param_name = "n".to_string();
        scope.insert(param_name.clone());

        let has_var = ast_hints.iter().any(|h| h == "ast_var") || true;
        let has_for = ast_hints.iter().any(|h| h == "ast_for");
        let has_while = ast_hints.iter().any(|h| h == "ast_while");
        let has_if = ast_hints.iter().any(|h| h == "ast_if");

        let mut body: Vec<Stmt> = Vec::new();
        let acc_name = "acc".to_string();
        if has_var {
            scope.insert(acc_name.clone());
            body.push(Stmt::VarDecl {
                name: acc_name.clone(),
                ty: IrType::Int,
                init: Expr::IntLit(0),
            });
        }

        if has_for {
            let loop_var = "i".to_string();
            scope.insert(loop_var.clone());
            let mut loop_body = Vec::new();
            if has_if {
                loop_body.push(Stmt::If {
                    cond: Expr::BinOp {
                        op: ">",
                        lhs: Box::new(Expr::Ident(loop_var.clone())),
                        rhs: Box::new(Expr::IntLit(0)),
                    },
                    then_body: vec![Stmt::Assign {
                        target: acc_name.clone(),
                        value: Expr::BinOp {
                            op: "+",
                            lhs: Box::new(Expr::Ident(acc_name.clone())),
                            rhs: Box::new(Expr::Ident(loop_var.clone())),
                        },
                    }],
                    else_body: Vec::new(),
                });
            } else {
                loop_body.push(Stmt::Assign {
                    target: acc_name.clone(),
                    value: Expr::BinOp {
                        op: "+",
                        lhs: Box::new(Expr::Ident(acc_name.clone())),
                        rhs: Box::new(Expr::Ident(loop_var.clone())),
                    },
                });
            }
            body.push(Stmt::ForRange {
                var: loop_var,
                start: Expr::IntLit(0),
                end: Expr::Ident(param_name.clone()),
                body: loop_body,
            });
        } else if has_while {
            body.push(Stmt::While {
                cond: Expr::BinOp {
                    op: "<",
                    lhs: Box::new(Expr::Ident(acc_name.clone())),
                    rhs: Box::new(Expr::Ident(param_name.clone())),
                },
                body: vec![Stmt::Assign {
                    target: acc_name.clone(),
                    value: Expr::BinOp {
                        op: "+",
                        lhs: Box::new(Expr::Ident(acc_name.clone())),
                        rhs: Box::new(Expr::IntLit(1)),
                    },
                }],
            });
        } else if has_if {
            body.push(Stmt::If {
                cond: Expr::BinOp {
                    op: ">",
                    lhs: Box::new(Expr::Ident(param_name.clone())),
                    rhs: Box::new(Expr::IntLit(0)),
                },
                then_body: vec![Stmt::Assign {
                    target: acc_name.clone(),
                    value: Expr::Ident(param_name.clone()),
                }],
                else_body: Vec::new(),
            });
        }

        let ret_expr = if scope.contains(&acc_name) {
            Expr::Ident(acc_name)
        } else {
            Expr::IntLit(0)
        };
        body.push(Stmt::Return { value: ret_expr });

        Program {
            items: vec![Stmt::FnDef {
                name: fn_name,
                params: vec![(param_name, IrType::Int)],
                ret_type: IrType::Int,
                body,
            }],
        }
    }
}

pub fn render_program(prog: &Program, lang: TargetLang) -> String {
    match lang {
        TargetLang::Python => render_python(prog),
        TargetLang::Rust => render_rust(prog),
        TargetLang::Cpp => render_cpp(prog),
    }
}

fn render_expr(expr: &Expr) -> String {
    match expr {
        Expr::Ident(s) => s.clone(),
        Expr::IntLit(v) => v.to_string(),
        Expr::FloatLit(v) => format!("{:.2}", v),
        Expr::StrLit(s) => format!("\"{}\"", s),
        Expr::BinOp { op, lhs, rhs } => format!("{} {} {}", render_expr(lhs), op, render_expr(rhs)),
        Expr::Call { callee, args } => {
            let a: Vec<String> = args.iter().map(render_expr).collect();
            format!("{}({})", callee, a.join(", "))
        }
    }
}

pub fn render_python(prog: &Program) -> String {
    let mut out = String::new();
    for stmt in &prog.items {
        render_py_stmt(stmt, 0, &mut out);
    }
    out
}

fn render_py_stmt(stmt: &Stmt, indent: usize, out: &mut String) {
    let pad = "    ".repeat(indent);
    match stmt {
        Stmt::FnDef { name, params, body, .. } => {
            let p: Vec<String> = params.iter().map(|(n, _)| n.clone()).collect();
            out.push_str(&format!("{}def {}({}):\n", pad, name, p.join(", ")));
            for s in body {
                render_py_stmt(s, indent + 1, out);
            }
        }
        Stmt::VarDecl { name, init, .. } | Stmt::Assign { target: name, value: init } => {
            out.push_str(&format!("{}{} = {}\n", pad, name, render_expr(init)));
        }
        Stmt::If { cond, then_body, else_body } => {
            out.push_str(&format!("{}if {}:\n", pad, render_expr(cond)));
            for s in then_body {
                render_py_stmt(s, indent + 1, out);
            }
            if !else_body.is_empty() {
                out.push_str(&format!("{}else:\n", pad));
                for s in else_body {
                    render_py_stmt(s, indent + 1, out);
                }
            }
        }
        Stmt::ForRange { var, start, end, body } => {
            out.push_str(&format!(
                "{}for {} in range({}, {}):\n",
                pad,
                var,
                render_expr(start),
                render_expr(end)
            ));
            for s in body {
                render_py_stmt(s, indent + 1, out);
            }
        }
        Stmt::While { cond, body } => {
            out.push_str(&format!("{}while {}:\n", pad, render_expr(cond)));
            for s in body {
                render_py_stmt(s, indent + 1, out);
            }
        }
        Stmt::Return { value } => {
            out.push_str(&format!("{}return {}\n", pad, render_expr(value)));
        }
        Stmt::ExprStmt(e) => {
            out.push_str(&format!("{}{}\n", pad, render_expr(e)));
        }
    }
}

pub fn render_rust(prog: &Program) -> String {
    let mut out = String::new();
    for stmt in &prog.items {
        render_rs_stmt(stmt, 0, &mut out);
    }
    out
}

fn rs_type(ty: IrType) -> &'static str {
    match ty {
        IrType::Int => "i64",
        IrType::Float => "f64",
        IrType::Str => "String",
    }
}

fn render_rs_stmt(stmt: &Stmt, indent: usize, out: &mut String) {
    let pad = "    ".repeat(indent);
    match stmt {
        Stmt::FnDef { name, params, ret_type, body } => {
            let p: Vec<String> = params
                .iter()
                .map(|(n, t)| format!("{}: {}", n, rs_type(*t)))
                .collect();
            out.push_str(&format!(
                "{}fn {}({}) -> {} {{\n",
                pad,
                name,
                p.join(", "),
                rs_type(*ret_type)
            ));
            for s in body {
                render_rs_stmt(s, indent + 1, out);
            }
            out.push_str(&format!("{}}}\n", pad));
        }
        Stmt::VarDecl { name, ty, init } => {
            out.push_str(&format!(
                "{}let mut {}: {} = {};\n",
                pad,
                name,
                rs_type(*ty),
                render_expr(init)
            ));
        }
        Stmt::Assign { target, value } => {
            out.push_str(&format!("{}{} = {};\n", pad, target, render_expr(value)));
        }
        Stmt::If { cond, then_body, else_body } => {
            out.push_str(&format!("{}if {} {{\n", pad, render_expr(cond)));
            for s in then_body {
                render_rs_stmt(s, indent + 1, out);
            }
            if !else_body.is_empty() {
                out.push_str(&format!("{}}} else {{\n", pad));
                for s in else_body {
                    render_rs_stmt(s, indent + 1, out);
                }
            }
            out.push_str(&format!("{}}}\n", pad));
        }
        Stmt::ForRange { var, start, end, body } => {
            out.push_str(&format!(
                "{}for {} in {}..{} {{\n",
                pad,
                var,
                render_expr(start),
                render_expr(end)
            ));
            for s in body {
                render_rs_stmt(s, indent + 1, out);
            }
            out.push_str(&format!("{}}}\n", pad));
        }
        Stmt::While { cond, body } => {
            out.push_str(&format!("{}while {} {{\n", pad, render_expr(cond)));
            for s in body {
                render_rs_stmt(s, indent + 1, out);
            }
            out.push_str(&format!("{}}}\n", pad));
        }
        Stmt::Return { value } => {
            out.push_str(&format!("{}return {};\n", pad, render_expr(value)));
        }
        Stmt::ExprStmt(e) => {
            out.push_str(&format!("{}{};\n", pad, render_expr(e)));
        }
    }
}

pub fn render_cpp(prog: &Program) -> String {
    let mut out = String::from("#include <iostream>\n\n");
    for stmt in &prog.items {
        render_cpp_stmt(stmt, 0, &mut out);
    }
    out
}

fn cpp_type(ty: IrType) -> &'static str {
    match ty {
        IrType::Int => "int",
        IrType::Float => "double",
        IrType::Str => "std::string",
    }
}

fn render_cpp_stmt(stmt: &Stmt, indent: usize, out: &mut String) {
    let pad = "    ".repeat(indent);
    match stmt {
        Stmt::FnDef { name, params, ret_type, body } => {
            let p: Vec<String> = params
                .iter()
                .map(|(n, t)| format!("{} {}", cpp_type(*t), n))
                .collect();
            out.push_str(&format!(
                "{}{} {}({}) {{\n",
                pad,
                cpp_type(*ret_type),
                name,
                p.join(", ")
            ));
            for s in body {
                render_cpp_stmt(s, indent + 1, out);
            }
            out.push_str(&format!("{}}}\n", pad));
        }
        Stmt::VarDecl { name, ty, init } => {
            out.push_str(&format!(
                "{}{} {} = {};\n",
                pad,
                cpp_type(*ty),
                name,
                render_expr(init)
            ));
        }
        Stmt::Assign { target, value } => {
            out.push_str(&format!("{}{} = {};\n", pad, target, render_expr(value)));
        }
        Stmt::If { cond, then_body, else_body } => {
            out.push_str(&format!("{}if ({}) {{\n", pad, render_expr(cond)));
            for s in then_body {
                render_cpp_stmt(s, indent + 1, out);
            }
            if !else_body.is_empty() {
                out.push_str(&format!("{}}} else {{\n", pad));
                for s in else_body {
                    render_cpp_stmt(s, indent + 1, out);
                }
            }
            out.push_str(&format!("{}}}\n", pad));
        }
        Stmt::ForRange { var, start, end, body } => {
            out.push_str(&format!(
                "{}for (int {} = {}; {} < {}; ++{}) {{\n",
                pad,
                var,
                render_expr(start),
                var,
                render_expr(end),
                var
            ));
            for s in body {
                render_cpp_stmt(s, indent + 1, out);
            }
            out.push_str(&format!("{}}}\n", pad));
        }
        Stmt::While { cond, body } => {
            out.push_str(&format!("{}while ({}) {{\n", pad, render_expr(cond)));
            for s in body {
                render_cpp_stmt(s, indent + 1, out);
            }
            out.push_str(&format!("{}}}\n", pad));
        }
        Stmt::Return { value } => {
            out.push_str(&format!("{}return {};\n", pad, render_expr(value)));
        }
        Stmt::ExprStmt(e) => {
            out.push_str(&format!("{}{};\n", pad, render_expr(e)));
        }
    }
}

/// Встроенный синтаксический автокритик: проверяет баланс скобок, кавычек и отступы.
pub fn validate_syntax(code: &str, lang: TargetLang) -> CodeValidation {
    if code.trim().is_empty() {
        return CodeValidation {
            is_valid: false,
            score: 0.0,
            error: Some("Empty code".to_string()),
        };
    }

    let mut stack: Vec<char> = Vec::new();
    let mut in_str = false;
    let mut prev_escape = false;

    for ch in code.chars() {
        if in_str {
            if prev_escape {
                prev_escape = false;
            } else if ch == '\\' {
                prev_escape = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '(' | '{' | '[' => stack.push(ch),
            ')' => {
                if stack.pop() != Some('(') {
                    return CodeValidation {
                        is_valid: false,
                        score: 0.1,
                        error: Some("Unmatched ')'".to_string()),
                    };
                }
            }
            '}' => {
                if stack.pop() != Some('{') {
                    return CodeValidation {
                        is_valid: false,
                        score: 0.1,
                        error: Some("Unmatched '}'".to_string()),
                    };
                }
            }
            ']' => {
                if stack.pop() != Some('[') {
                    return CodeValidation {
                        is_valid: false,
                        score: 0.1,
                        error: Some("Unmatched ']'".to_string()),
                    };
                }
            }
            _ => {}
        }
    }

    if in_str {
        return CodeValidation {
            is_valid: false,
            score: 0.1,
            error: Some("Unclosed string literal".to_string()),
        };
    }
    if !stack.is_empty() {
        return CodeValidation {
            is_valid: false,
            score: 0.1,
            error: Some("Unclosed bracket".to_string()),
        };
    }

    if lang == TargetLang::Python {
        for line in code.lines() {
            if line.trim().is_empty() {
                continue;
            }
            let spaces = line.chars().take_while(|&c| c == ' ').count();
            if spaces % 4 != 0 {
                return CodeValidation {
                    is_valid: false,
                    score: 0.3,
                    error: Some("Invalid Python indentation".to_string()),
                };
            }
        }
    }

    CodeValidation {
        is_valid: true,
        score: 1.0,
        error: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_decode_and_render_all_languages() {
        let hints = vec![
            "ast_fn".to_string(),
            "ast_var".to_string(),
            "ast_for".to_string(),
            "ast_if".to_string(),
            "ast_ret".to_string(),
        ];
        let ids = vec!["sum_positive".to_string()];
        let prog = CodeDecoder::decode(&hints, &ids);

        for lang in [TargetLang::Python, TargetLang::Rust, TargetLang::Cpp] {
            let rendered = render_program(&prog, lang);
            let val = validate_syntax(&rendered, lang);
            assert!(val.is_valid, "Expected valid syntax for {:?}, got: {:?}\n{}", lang, val.error, rendered);
            assert_eq!(val.score, 1.0);
        }
    }

    #[test]
    fn test_autocritic_detects_broken_syntax() {
        let broken_rs = "fn main() { let x = (1 + 2; }";
        let val = validate_syntax(broken_rs, TargetLang::Rust);
        assert!(!val.is_valid);
        assert!(val.score < 0.5);
    }
}
