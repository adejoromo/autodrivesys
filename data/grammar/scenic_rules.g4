/**
 * Phase 3 — Week 7
 * ANTLR4 grammar skeleton for Scenic rule validation.
 * 
 * TODO (Week 7):
 *   1. Extend productions to cover full Scenic 2.x syntax subset
 *   2. Generate Python parser:
 *      antlr4 -Dlanguage=Python3 -visitor scenic_rules.g4
 *   3. Wire generated parser into phase3_validator/rules_validator.py
 */

grammar ScenicRules;

// -----------------------------------------------------------------------
// Parser Rules
// -----------------------------------------------------------------------

program
    : statement* EOF
    ;

statement
    : assignment
    | egoDecl
    | actorDecl
    | behaviorDecl
    | scenarioDecl
    | requireStmt
    | paramStmt
    ;

egoDecl
    : 'ego' '=' actorExpr
    ;

actorDecl
    : ID '=' actorExpr
    ;

actorExpr
    : actorType '(' argList? ')'        # ActorCall
    | actorType 'at' position           # ActorAt
    | actorType 'facing' expr           # ActorFacing
    ;

actorType
    : 'Car' | 'Pedestrian' | 'Truck' | 'Bicycle' | 'Motorcycle'
    ;

behaviorDecl
    : 'behavior' ID '(' paramList? ')' ':' NEWLINE INDENT statement* DEDENT
    ;

scenarioDecl
    : 'scenario' ID '(' paramList? ')' ':' NEWLINE INDENT statement* DEDENT
    ;

requireStmt
    : 'require' expr
    ;

paramStmt
    : 'param' ID '=' expr
    ;

assignment
    : ID '=' expr
    ;

argList
    : arg (',' arg)*
    ;

arg
    : (ID '=')? expr
    ;

paramList
    : ID (',' ID)*
    ;

position
    : '(' expr ',' expr ')'
    ;

expr
    : NUMBER
    | STRING
    | ID
    | expr '+' expr
    | expr '-' expr
    | expr '*' expr
    | expr '/' expr
    | '(' expr ')'
    ;

// -----------------------------------------------------------------------
// Lexer Rules
// -----------------------------------------------------------------------

NUMBER  : [0-9]+ ('.' [0-9]+)? ;
STRING  : '"' (~["\r\n])* '"' | '\'' (~['\r\n])* '\'' ;
ID      : [a-zA-Z_][a-zA-Z0-9_]* ;
NEWLINE : [\r\n]+ ;
INDENT  : ; // Managed externally (Python indentation)
DEDENT  : ; // Managed externally
WS      : [ \t]+ -> skip ;
COMMENT : '#' ~[\r\n]* -> skip ;
