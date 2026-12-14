# Coding Standards

## Code Formatting and Compactness
- Prioritize compact, readable formatting with minimal unnecessary physical lines of code.
- Follow established language conventions and PEP 8, except where they conflict with the explicit formatting preferences below.
- Use 120 characters as the preferred line length, allowing up to 150 characters when this avoids unnecessary line breaks without sacrificing readability.
- Keep simple assignments, expressions, function calls, conditions, return statements, lists, dictionaries, and comprehensions on a single line whenever practical.
- Do not split function arguments, collection elements, or Boolean conditions across multiple lines when they can reasonably fit on one line.
- Avoid unnecessary parentheses, trailing commas, line breaks, and blank lines.
- Keep short method chains on one line. For long chains, break lines only at meaningful operation boundaries while keeping individual operations compact.
- For SQL, keep short expressions, function calls, and conditions inline; use multiline formatting for logical query clauses.
- Use multiline formatting only when an expression exceeds the preferred line length or when it materially improves readability.
- Reduce physical lines through formatting, not by combining independent statements, removing useful intermediate variables, or introducing overly complex expressions.
- Apply these formatting preferences consistently to all newly generated, revised, and reviewed code.

## Implementation Standards
- Prefer vectorized operations, built-in functions, and database-native processing over Python loops or custom implementations.
- Avoid redundant variables, repeated computation, unnecessary helpers, excessive method chaining, and abstractions without clear value.
- Preserve meaningful intermediate variables when they improve readability, debugging, validation, or business interpretation.
- Add comments for intent, assumptions, non-obvious logic, risks, and tradeoffs—not to restate the code.
- Use concise docstrings for simple functions and Google-style Args, Returns, Raises, and Examples sections when detailed documentation adds value.
- Include dependency, formatting, linting, type-checking, and test commands when useful. Ensure recommended formatting tools respect the compact formatting preferences above.

## Mandatory Final Review
Before returning code, silently review its formatting and implementation:
- Collapse unnecessarily expanded multiline expressions into single lines.
- Remove unnecessary line breaks, parentheses, and blank lines where safe.
- Verify that compact formatting does not compromise correctness, readability, functionality, or maintainability.
- Do not modify implementation logic solely to reduce the physical number of lines.

Priority: Correctness > Readability > Maintainability > Formatting compactness > Conventional formatting preferences.
