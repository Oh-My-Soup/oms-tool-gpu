//! Bounded lexer and recursive-descent parser for elementwise math expressions.

use crate::{
    error::GpuError,
    expression::{
        ArithOp, BinaryFn, CompareOp, PredicateExpr, ScalarExpr, TernaryFn, UnaryFn, Variable,
    },
};

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Number(f32),
    Ident(String),
    LParen,
    RParen,
    Comma,
    Question,
    Colon,
    Plus,
    Minus,
    Star,
    Slash,
    EqEq,
    NotEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
}

#[derive(Debug, Clone)]
enum ParsedNode {
    Scalar { expr: ScalarExpr, depth: usize },
    Predicate { expr: PredicateExpr, depth: usize },
}

impl ParsedNode {
    fn into_scalar(self) -> Result<(ScalarExpr, usize), GpuError> {
        match self {
            Self::Scalar { expr, depth } => Ok((expr, depth)),
            Self::Predicate { .. } => Err(GpuError::ExpressionSyntax(
                "comparison predicate must be used as the condition of `?:`".to_owned(),
            )),
        }
    }
}

/// Output of parsing a bounded expression: root AST node, max depth, and node count.
pub(super) struct ParsedExpression {
    pub(super) root: ScalarExpr,
    pub(super) depth: usize,
    pub(super) node_count: usize,
}

/// Tokenize and parse `trimmed` subject to `max_depth` and `max_nodes`.
pub(super) fn parse_expression(
    trimmed: &str,
    max_depth: usize,
    max_nodes: usize,
) -> Result<ParsedExpression, GpuError> {
    let tokens = tokenize(trimmed)?;
    if tokens.is_empty() {
        return Err(GpuError::ExpressionSyntax(
            "expression contains no tokens".to_owned(),
        ));
    }

    let mut parser = Parser {
        tokens: &tokens,
        pos: 0,
        node_count: 0,
        max_depth,
        max_nodes,
    };
    let (root, depth) = parser.parse(0, 0)?.into_scalar()?;
    if parser.pos != tokens.len() {
        let next_pos = parser.pos.saturating_add(1);
        return Err(GpuError::ExpressionSyntax(format!(
            "unexpected trailing token at position {next_pos}"
        )));
    }
    Ok(ParsedExpression {
        root,
        depth,
        node_count: parser.node_count.max(1),
    })
}

fn tokenize(source: &str) -> Result<Vec<Token>, GpuError> {
    let bytes = source.as_bytes();
    let total = bytes.len();
    let mut pos: usize = 0;
    let mut tokens = Vec::new();

    while pos < total {
        let Some(&byte) = bytes.get(pos) else {
            break;
        };
        if byte.is_ascii_whitespace() {
            pos = pos.saturating_add(1);
            continue;
        }

        if byte.is_ascii_digit()
            || (byte == b'.'
                && bytes
                    .get(pos.saturating_add(1))
                    .is_some_and(u8::is_ascii_digit))
        {
            let start = pos;
            let mut saw_dot = false;
            while let Some(&ch) = bytes.get(pos) {
                if ch.is_ascii_digit() {
                    pos = pos.saturating_add(1);
                } else if ch == b'.' && !saw_dot {
                    saw_dot = true;
                    pos = pos.saturating_add(1);
                } else {
                    break;
                }
            }
            if matches!(bytes.get(pos), Some(b'e' | b'E')) {
                let mut scan = pos.saturating_add(1);
                if matches!(bytes.get(scan), Some(b'+' | b'-')) {
                    scan = scan.saturating_add(1);
                }
                let digit_start = scan;
                while bytes.get(scan).is_some_and(u8::is_ascii_digit) {
                    scan = scan.saturating_add(1);
                }
                if scan == digit_start {
                    return Err(GpuError::ExpressionSyntax(format!(
                        "malformed exponent at byte offset {pos}"
                    )));
                }
                pos = scan;
            }
            let slice = source.get(start..pos).ok_or_else(|| {
                GpuError::ExpressionSyntax("numeric token boundary error".to_owned())
            })?;
            let parsed = slice.parse::<f32>().map_err(|_| {
                GpuError::ExpressionSyntax(format!("invalid numeric literal `{slice}`"))
            })?;
            if !parsed.is_finite() {
                return Err(GpuError::NonFiniteValue(format!(
                    "numeric literal `{slice}` overflows finite f32 range"
                )));
            }
            tokens.push(Token::Number(parsed));
            continue;
        }

        if byte.is_ascii_alphabetic() || byte == b'_' {
            let start = pos;
            pos = pos.saturating_add(1);
            while bytes
                .get(pos)
                .is_some_and(|ch| ch.is_ascii_alphanumeric() || *ch == b'_')
            {
                pos = pos.saturating_add(1);
            }
            let ident = source.get(start..pos).ok_or_else(|| {
                GpuError::ExpressionSyntax("identifier token boundary error".to_owned())
            })?;
            tokens.push(Token::Ident(ident.to_owned()));
            continue;
        }

        let next_byte = bytes.get(pos.saturating_add(1)).copied();
        let (token, width) = match (byte, next_byte) {
            (b'=', Some(b'=')) => (Token::EqEq, 2),
            (b'!', Some(b'=')) => (Token::NotEq, 2),
            (b'<', Some(b'=')) => (Token::LtEq, 2),
            (b'>', Some(b'=')) => (Token::GtEq, 2),
            (b'<', _) => (Token::Lt, 1),
            (b'>', _) => (Token::Gt, 1),
            (b'+', _) => (Token::Plus, 1),
            (b'-', _) => (Token::Minus, 1),
            (b'*', _) => (Token::Star, 1),
            (b'/', _) => (Token::Slash, 1),
            (b'(', _) => (Token::LParen, 1),
            (b')', _) => (Token::RParen, 1),
            (b',', _) => (Token::Comma, 1),
            (b'?', _) => (Token::Question, 1),
            (b':', _) => (Token::Colon, 1),
            _ => {
                return Err(GpuError::ExpressionSyntax(format!(
                    "unsupported character at byte offset {pos}"
                )));
            }
        };
        tokens.push(token);
        pos = pos.checked_add(width).ok_or_else(|| {
            GpuError::ExpressionSyntax("token scanner position overflow".to_owned())
        })?;
    }

    Ok(tokens)
}

fn infix_precedence(token: &Token) -> Option<(u8, bool)> {
    match token {
        Token::EqEq | Token::NotEq | Token::Lt | Token::LtEq | Token::Gt | Token::GtEq => {
            Some((1, true))
        }
        Token::Plus | Token::Minus => Some((2, false)),
        Token::Star | Token::Slash => Some((3, false)),
        _ => None,
    }
}

struct Parser<'src> {
    tokens: &'src [Token],
    pos: usize,
    node_count: usize,
    max_depth: usize,
    max_nodes: usize,
}

impl Parser<'_> {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn advance(&mut self) -> Option<&Token> {
        let token = self.tokens.get(self.pos)?;
        self.pos = self.pos.saturating_add(1);
        Some(token)
    }

    fn record_node(&mut self) -> Result<(), GpuError> {
        let next = self.node_count.checked_add(1).ok_or_else(|| {
            GpuError::LimitExceeded("expression node counter overflow".to_owned())
        })?;
        if next > self.max_nodes {
            return Err(GpuError::LimitExceeded(format!(
                "expression exceeds max_expr_nodes ({})",
                self.max_nodes
            )));
        }
        self.node_count = next;
        Ok(())
    }

    fn combine_depth(&self, first: usize, second: usize, third: usize) -> Result<usize, GpuError> {
        let deepest = first.max(second).max(third);
        let next = deepest.checked_add(1).ok_or_else(|| {
            GpuError::LimitExceeded("expression depth counter overflow".to_owned())
        })?;
        if next > self.max_depth {
            return Err(GpuError::LimitExceeded(format!(
                "expression nesting depth exceeds max_expr_depth ({})",
                self.max_depth
            )));
        }
        Ok(next)
    }

    fn expect_token(&mut self, expected: &Token, label: &str) -> Result<(), GpuError> {
        match self.advance() {
            Some(tok) if tok == expected => Ok(()),
            _ => Err(GpuError::ExpressionSyntax(format!(
                "expected `{label}` near token {}",
                self.pos
            ))),
        }
    }

    fn parse(&mut self, level: usize, min_prec: u8) -> Result<ParsedNode, GpuError> {
        if level > self.max_depth {
            return Err(GpuError::LimitExceeded(format!(
                "expression nesting depth exceeds max_expr_depth ({})",
                self.max_depth
            )));
        }
        let next_level = level
            .checked_add(1)
            .ok_or_else(|| GpuError::LimitExceeded("parser nesting level overflow".to_owned()))?;

        let mut left = self.parse_primary(level)?;

        while let Some((prec, is_cmp)) = self.peek().and_then(infix_precedence) {
            if prec < min_prec {
                break;
            }
            let Some(op_tok) = self.advance().cloned() else {
                break;
            };
            self.record_node()?;
            let (lhs_expr, lhs_depth) = left.into_scalar()?;
            let next_prec = prec.saturating_add(1);
            let (rhs_expr, rhs_depth) = self.parse(next_level, next_prec)?.into_scalar()?;
            let depth = self.combine_depth(lhs_depth, rhs_depth, 0)?;

            if is_cmp {
                let cmp_op = match op_tok {
                    Token::EqEq => CompareOp::Eq,
                    Token::NotEq => CompareOp::Ne,
                    Token::Lt => CompareOp::Lt,
                    Token::LtEq => CompareOp::Le,
                    Token::Gt => CompareOp::Gt,
                    Token::GtEq => CompareOp::Ge,
                    _ => {
                        return Err(GpuError::ExpressionSyntax(
                            "unexpected comparison token".to_owned(),
                        ));
                    }
                };
                left = ParsedNode::Predicate {
                    expr: PredicateExpr {
                        op: cmp_op,
                        lhs: lhs_expr,
                        rhs: rhs_expr,
                    },
                    depth,
                };
            } else {
                let arith_op = match op_tok {
                    Token::Plus => ArithOp::Add,
                    Token::Minus => ArithOp::Sub,
                    Token::Star => ArithOp::Mul,
                    Token::Slash => ArithOp::Div,
                    _ => {
                        return Err(GpuError::ExpressionSyntax(
                            "unexpected arithmetic token".to_owned(),
                        ));
                    }
                };
                left = ParsedNode::Scalar {
                    expr: ScalarExpr::Binary {
                        op: arith_op,
                        lhs: Box::new(lhs_expr),
                        rhs: Box::new(rhs_expr),
                    },
                    depth,
                };
            }
        }

        if min_prec == 0 && matches!(self.peek(), Some(Token::Question)) {
            let (cond, cond_depth) = match left {
                ParsedNode::Predicate { expr, depth } => (expr, depth),
                ParsedNode::Scalar { .. } => {
                    return Err(GpuError::ExpressionSyntax(
                        "expected comparison predicate before `?`".to_owned(),
                    ));
                }
            };
            self.advance();
            self.record_node()?;
            let (when_true, true_depth) = self.parse(next_level, 0)?.into_scalar()?;
            self.expect_token(&Token::Colon, ":")?;
            let (when_false, false_depth) = self.parse(next_level, 0)?.into_scalar()?;
            let depth = self.combine_depth(cond_depth, true_depth, false_depth)?;
            return Ok(ParsedNode::Scalar {
                expr: ScalarExpr::Conditional {
                    cond: Box::new(cond),
                    when_true: Box::new(when_true),
                    when_false: Box::new(when_false),
                },
                depth,
            });
        }

        Ok(left)
    }

    fn parse_primary(&mut self, level: usize) -> Result<ParsedNode, GpuError> {
        let next_level = level
            .checked_add(1)
            .ok_or_else(|| GpuError::LimitExceeded("parser nesting level overflow".to_owned()))?;
        let token = self
            .advance()
            .cloned()
            .ok_or_else(|| GpuError::ExpressionSyntax("expected expression".to_owned()))?;

        match token {
            Token::LParen => {
                let inner = self.parse(next_level, 0)?;
                self.expect_token(&Token::RParen, ")")?;
                Ok(inner)
            }
            Token::Plus => {
                self.record_node()?;
                let (arg, arg_depth) = self.parse(next_level, 4)?.into_scalar()?;
                let depth = self.combine_depth(arg_depth, 0, 0)?;
                Ok(ParsedNode::Scalar { expr: arg, depth })
            }
            Token::Minus => {
                self.record_node()?;
                let (arg, arg_depth) = self.parse(next_level, 4)?.into_scalar()?;
                let depth = self.combine_depth(arg_depth, 0, 0)?;
                Ok(ParsedNode::Scalar {
                    expr: ScalarExpr::Neg(Box::new(arg)),
                    depth,
                })
            }
            Token::Number(val) => {
                self.record_node()?;
                Ok(ParsedNode::Scalar {
                    expr: ScalarExpr::Literal(val),
                    depth: 0,
                })
            }
            Token::Ident(name) => self.parse_ident(&name, next_level),
            _ => Err(GpuError::ExpressionSyntax(format!(
                "unexpected token at position {}",
                self.pos
            ))),
        }
    }

    fn parse_ident(&mut self, name: &str, next_level: usize) -> Result<ParsedNode, GpuError> {
        let variable = match name {
            "x" => Some(Variable::ValX),
            "y" => Some(Variable::ValY),
            "i" => Some(Variable::Index),
            "n" => Some(Variable::Length),
            "iter" => Some(Variable::Iteration),
            "pi" | "PI" => Some(Variable::ConstPi),
            "e" | "E" => Some(Variable::ConstE),
            _ => None,
        };
        if let Some(var) = variable {
            self.record_node()?;
            return Ok(ParsedNode::Scalar {
                expr: ScalarExpr::Var(var),
                depth: 0,
            });
        }

        if let Some(func) = UnaryFn::from_name(name) {
            self.record_node()?;
            self.expect_token(&Token::LParen, "(")?;
            let (arg, arg_depth) = self.parse(next_level, 0)?.into_scalar()?;
            self.expect_token(&Token::RParen, ")")?;
            let depth = self.combine_depth(arg_depth, 0, 0)?;
            return Ok(ParsedNode::Scalar {
                expr: ScalarExpr::UnaryCall {
                    func,
                    arg: Box::new(arg),
                },
                depth,
            });
        }

        if let Some(func) = BinaryFn::from_name(name) {
            self.record_node()?;
            self.expect_token(&Token::LParen, "(")?;
            let (first, first_depth) = self.parse(next_level, 0)?.into_scalar()?;
            self.expect_token(&Token::Comma, ",")?;
            let (second, second_depth) = self.parse(next_level, 0)?.into_scalar()?;
            self.expect_token(&Token::RParen, ")")?;
            let depth = self.combine_depth(first_depth, second_depth, 0)?;
            return Ok(ParsedNode::Scalar {
                expr: ScalarExpr::BinaryCall {
                    func,
                    first: Box::new(first),
                    second: Box::new(second),
                },
                depth,
            });
        }

        if let Some(func) = TernaryFn::from_name(name) {
            self.record_node()?;
            self.expect_token(&Token::LParen, "(")?;
            let (first, first_depth) = self.parse(next_level, 0)?.into_scalar()?;
            self.expect_token(&Token::Comma, ",")?;
            let (second, second_depth) = self.parse(next_level, 0)?.into_scalar()?;
            self.expect_token(&Token::Comma, ",")?;
            let (third, third_depth) = self.parse(next_level, 0)?.into_scalar()?;
            self.expect_token(&Token::RParen, ")")?;
            let depth = self.combine_depth(first_depth, second_depth, third_depth)?;
            return Ok(ParsedNode::Scalar {
                expr: ScalarExpr::TernaryCall {
                    func,
                    first: Box::new(first),
                    second: Box::new(second),
                    third: Box::new(third),
                },
                depth,
            });
        }

        Err(GpuError::ExpressionSyntax(format!(
            "unknown identifier `{name}`"
        )))
    }
}
