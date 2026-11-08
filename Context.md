# Context

Standing rules for the agent. Follow them on every task, without exception.

## 1. Read the documents first
Before building any feature the user asks for, always read and refer to:
- `PRD`
- `PromptUpdated.md`
- `Prompt.md`

## 2. Plan before building
Always create an implementation plan before adding or building any feature the user asks for. Do not start coding until the plan exists.

## 3. Keep comments minimal
Use few comments, and only where necessary. Comment only to explain:
- what the file does
- what a function does
- what an agent does
- a part of the code that is not obvious

## 4. Let the user run small commands
For small commands (installations, running scripts, etc.), tell the user to run them in the terminal instead of running them yourself. This saves tokens.

## 5. Build in small increments
Always divide a large feature into smaller features and build them one by one. Never build everything at once.

## 6. Production-ready, per the document
Whatever the feature is, make sure it is production ready **according to the document**.
- No assumptions are allowed.
- If something is not specified in the document, ask the user instead of guessing.

## 7. The user's choice comes first
Always put the user's choice first. Never decide or do anything until the user tells you to.