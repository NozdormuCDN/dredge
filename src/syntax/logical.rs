use crate::syntax::types::PatternId;
use thiserror::Error;
use winnow::Parser;
use winnow::Result as WResult;
use winnow::ascii::{digit1, multispace0};
use winnow::combinator::{alt, delimited, preceded, repeat};
use winnow::error::ContextError;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LogicalOp {
    Term(PatternId),
    Not(Box<LogicalOp>),
    And(Vec<LogicalOp>),
    Or(Vec<LogicalOp>),
}

#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[error("invalid logical combination expression: {0}")]
pub struct LogicalParseError(pub String);

pub fn parse_logical_combination(input: &str) -> Result<LogicalOp, LogicalParseError> {
    parse_or
        .parse(input.trim())
        .map_err(|e| LogicalParseError(e.to_string()))
}

fn ws<'a, O, F>(inner: F) -> impl Parser<&'a str, O, ContextError>
where
    F: Parser<&'a str, O, ContextError>,
{
    delimited(multispace0, inner, multispace0)
}

fn parse_or(input: &mut &str) -> WResult<LogicalOp> {
    let first = parse_and.parse_next(input)?;
    let rest: Vec<LogicalOp> = repeat(0.., preceded(ws('|'), parse_and)).parse_next(input)?;
    if rest.is_empty() {
        Ok(first)
    } else {
        let mut items = Vec::with_capacity(1 + rest.len());
        items.push(first);
        items.extend(rest);
        Ok(LogicalOp::Or(items))
    }
}

fn parse_and(input: &mut &str) -> WResult<LogicalOp> {
    let first = parse_unary.parse_next(input)?;
    let rest: Vec<LogicalOp> = repeat(0.., preceded(ws('&'), parse_unary)).parse_next(input)?;
    if rest.is_empty() {
        Ok(first)
    } else {
        let mut items = Vec::with_capacity(1 + rest.len());
        items.push(first);
        items.extend(rest);
        Ok(LogicalOp::And(items))
    }
}

fn parse_unary(input: &mut &str) -> WResult<LogicalOp> {
    alt((
        preceded(ws('!'), parse_unary).map(|inner| LogicalOp::Not(Box::new(inner))),
        delimited(ws('('), parse_or, ws(')')),
        ws(digit1).try_map(|s: &str| s.parse::<u32>().map(|id| LogicalOp::Term(PatternId(id)))),
    ))
    .parse_next(input)
}
