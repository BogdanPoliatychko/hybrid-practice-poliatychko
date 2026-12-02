"""HYBRID (neuro-symbolic) pipeline with general task-family routing:

    problem --(router)--> focused LLM formalizer --> IR --> validation (+1 retry) --> Z3 solver --> presentation
"""
import ast
import json
import keyword
import re
from typing import Any, Optional

from pydantic import BaseModel

import ir_solver
import llm
from answer import Answer


class HybridError(Exception):
    """The hybrid pipeline could not produce an answer (recorded by run.py as an error, not as status "none")."""


class IRModel(BaseModel):
    """JSON schema the formalizer must follow.

    All fields are required so Ollama's grammar always emits `world_facts` and
    `mapping` BEFORE `variables` and `constraints`.
    """
    world_facts: list[str]
    mapping: dict[str, str]
    variables: dict[str, Any]
    all_different: list[list[str]]
    constraints: list[str]
    objective: Optional[dict[str, str]]


SYSTEM = "You translate logic puzzles into a formal constraint IR. Output ONLY valid JSON."

BASE_IR_SPEC = """IR JSON schema:
{
  "world_facts": ["<short unstated fact if needed>", ...],
  "mapping": {"1": "<label1>", ...},                                 integer -> exact label from puzzle ({} if plain numbers)
  "variables": {"<name>": [lo, hi]  or  {"values": [v1, v2, ...]}},  integer variables and domains
  "all_different": [["<name>", ...], ...],                           groups whose values must all differ
  "constraints": ["<expression>", ...],                              every expression must be true
  "objective": null
}
Allowed syntax: integers, variable names (letters/digits/underscores), + - * // %, == != < <= > >=, and, or, not, abs(), parentheses.
NEVER use strings in constraints, NEVER use min(), max(), sum(), or sets {}."""

PROMPTS: dict[str, str] = {
    "knights_knaves": """Translate this knights-and-knaves puzzle into IR JSON. Do NOT solve it.

{ir_spec}
Inside arithmetic, a comparison evaluates to 1 (true) or 0 (false).

RULES:
1. Every person gets domain [0, 1] (1 = knight / tells truth, 0 = knave / lies). Put {{"0": "knave", "1": "knight"}} in "mapping". Set "all_different": [] and "objective": null.
2. EVERY person X's statement S MUST be encoded as "(X == 1) == (S)".
3. Exact translation templates (do NOT add extra "not"):
   - "A is a knight" -> "(A == 1)";  "A is a knave" -> "(A == 0)"
   - "A and B are of different kinds" -> "(A != B)";  "same kind" -> "(A == B)"
   - "A and B are both knaves" -> "((A == 0) and (B == 0))"
   - "A is a knave or B is a knight" -> "((A == 0) or (B == 1))"
   - "If P then Q" -> "((P) <= (Q))"   (e.g. "If A is a knight, then B is a knave" -> "((A == 1) <= (B == 0))")
   - "Exactly k of us are knights" -> "((A == 1) + (B == 1) + ... == k)"  (include EVERY person once)
   - "At most k of us are knaves" -> "((A == 0) + (B == 0) + ... <= k)"   (each term is (Person == 0), NEVER put "== 0" after the sum!)

EXAMPLE:
Puzzle: Alice, Bob, Carol and Dave are knights or knaves.
Alice says: "Exactly two of us four are knights."
Bob says: "Alice and Carol are of different kinds."
Carol says: "If Alice is a knight, then Dave is a knave."
Dave says: "At most one of us four is a knave."
IR:
{{
  "world_facts": ["Knights tell the truth (1); knaves lie (0)."],
  "mapping": {{"0": "knave", "1": "knight"}},
  "variables": {{"Alice": [0, 1], "Bob": [0, 1], "Carol": [0, 1], "Dave": [0, 1]}},
  "all_different": [],
  "constraints": [
    "(Alice == 1) == ((Alice == 1) + (Bob == 1) + (Carol == 1) + (Dave == 1) == 2)",
    "(Bob == 1) == (Alice != Carol)",
    "(Carol == 1) == ((Alice == 1) <= (Dave == 0))",
    "(Dave == 1) == ((Alice == 0) + (Bob == 0) + (Carol == 0) + (Dave == 0) <= 1)"
  ],
  "objective": null
}}

Puzzle:
{text}
{feedback}""",

    "numeric": """Translate this numerical logic puzzle into IR JSON. Do NOT solve it.

{ir_spec}

RULES:
1. Set "mapping": {{}} and "objective": null.
2. DOMAINS (critical distinction!):
   - Explicit list of 3+ non-consecutive numbers given in the puzzle (e.g. "4, 7 and 10" or "2001, 2004, 2009"): use {{"values": [4, 7, 10]}}.
   - Unknown whole numbers / continuous range (e.g. ages from 1 to 120): ALWAYS use a plain 2-element list [1, 120]. NEVER write {{"values": [1, 120]}} (that would only allow 1 and 120!).
3. Use "all_different" if the puzzle states all values are different.
4. NEVER use min(), max(), or sum().
   - If an explicit list of values is given and all values are different: "X is the youngest / smallest / earliest" -> "X == <smallest_value>"; "X is the oldest / largest / latest" -> "X == <largest_value>".
   - If NO explicit list is given: "X is the youngest / smallest" -> write "X < Y" for EVERY other variable Y.
   - "A is k older/greater than B" -> "A == B + k".
   - "k years ago" -> "(A - k)"; "in k years" -> "(A + k)".
   - "A was k years old when B was born" -> "A == B + k".

EXAMPLE 1 (explicit list of values):
Puzzle: Tom, Mia and Zoe are 3, 6 and 9 years old, all different. 1. Mia is 3 years older than Tom. 2. Zoe is the youngest.
IR:
{{
  "world_facts": ["Exact allowed ages are 3, 6, 9; smallest is 3."],
  "mapping": {{}},
  "variables": {{"Tom": {{"values": [3, 6, 9]}}, "Mia": {{"values": [3, 6, 9]}}, "Zoe": {{"values": [3, 6, 9]}}}},
  "all_different": [["Tom", "Mia", "Zoe"]],
  "constraints": [
    "Mia == Tom + 3",
    "Zoe == 3"
  ],
  "objective": null
}}

EXAMPLE 2 (algebra — unknown ages):
Puzzle: Ana and Ben have whole-number ages. Ana was 20 years old when Ben was born. Five years ago, Ana was 3 times as old as Ben.
IR:
{{
  "world_facts": ["Ages are positive whole numbers."],
  "mapping": {{}},
  "variables": {{"Ana": [1, 120], "Ben": [1, 120]}},
  "all_different": [],
  "constraints": [
    "Ana == Ben + 20",
    "(Ana - 5) == 3 * (Ben - 5)"
  ],
  "objective": null
}}

Puzzle:
{text}
{feedback}""",

    "optimisation": """Translate this optimisation puzzle into IR JSON. Do NOT solve it.

{ir_spec}
For optimisation problems ONLY, set "objective": {{"maximize": "<expr>"}} or {{"minimize": "<expr>"}}.
Inside arithmetic, a comparison evaluates to 1 (true) or 0 (false).

RULES:
1. For subset selection, use [0, 1] variables (1 = selected, 0 = not selected). For assignment/colouring, use [1, N] variables.
2. Encode every budget, dependency ("A only if B" -> "A <= B"), incompatibility ("not both A and B" -> "A + B <= 1"), and minimum count constraint.
3. Put the exact quantity to maximise or minimise in "objective".

Puzzle:
{text}
{feedback}""",

    "assignment": """Translate this assignment/ordering/scheduling puzzle into IR JSON. Do NOT solve it.

{ir_spec}

RULES:
1. INTEGERS ONLY: Map categories (cities, drinks, months, days, slots) to 1, 2, 3... and record the EXACT full labels from the puzzle in "mapping" (e.g. {{"1": "January", "2": "February"}}).
2. DOMAINS: Always use EXACTLY two integers [lo, hi] (e.g. [1, 3] or [1, 4]). NEVER write [1, 2, 3].
3. ALL_DIFFERENT: Put variables that must take unique values into "all_different". Set "objective": null.
4. TRANSLATE EVERY SINGLE PART OF EVERY CLUE:
   - "X is neither A nor B" MUST produce TWO separate constraints: "X != A" AND "X != B". NEVER omit either one!
   - "B is immediately after A" -> "B == A + 1". "A is earlier / to the left of B" -> "A < B". "Next to" -> "abs(A - B) == 1".
5. CALENDAR / WORKWEEK FACTS:
   - Put unstated facts in "world_facts" first (e.g. Mon=1..Fri=5; non-leap year month lengths: January=31, February=28, March=31, April=30, May=31, June=30, July=31, August=31, September=30, October=31, November=30, December=31).
   - ALWAYS check YOUR OWN "mapping" indices before writing constraints!
   - NEVER write "Var == 28", "Var == 30", or "Var == 31" when Var is a month index!
   - Instead, match the day count to the month index (or indices) in "mapping":
     * If only one month has that day count -> "Var == <its_index_in_mapping>"
     * If two months have that day count (e.g. indices i and j both have 31 days) -> "(Var == i) or (Var == j)"

EXAMPLE 1 (matching with neither...nor):
Puzzle: Three friends — Max, Leo and Sam — wear Red, Blue and Green shirts, one each.
1. Sam wears neither Blue nor Red.
2. Leo does not wear Red.
IR:
{{
  "world_facts": [],
  "mapping": {{"1": "Red", "2": "Blue", "3": "Green"}},
  "variables": {{"Max": [1, 3], "Leo": [1, 3], "Sam": [1, 3]}},
  "all_different": [["Max", "Leo", "Sam"]],
  "constraints": [
    "Sam != 2",
    "Sam != 1",
    "Leo != 1"
  ],
  "objective": null
}}

EXAMPLE 2 (calendar / months):
Puzzle: Three workshops — Design, Code and QA — are held on the last day of May, June or July 2025 (non-leap year), one per month.
1. Design is held on the 31st.
2. Code's date has the smallest day-of-month number.
IR:
{{
  "world_facts": ["Non-leap year 2025: May (1)=31 days, June (2)=30 days, July (3)=31 days. Smallest is June (2). Months with 31 days are May (1) and July (3)."],
  "mapping": {{"1": "May", "2": "June", "3": "July"}},
  "variables": {{"Design": [1, 3], "Code": [1, 3], "QA": [1, 3]}},
  "all_different": [["Design", "Code", "QA"]],
  "constraints": [
    "(Design == 1) or (Design == 3)",
    "Code == 2"
  ],
  "objective": null
}}

Puzzle:
{text}
{feedback}""",
}


def classify_puzzle(problem: dict) -> str:
    """General task-family router based purely on the puzzle's answer_format."""
    af = problem.get("answer_format", "").lower()
    if "objective" in af:
        return "optimisation"
    if "knight" in af and "knave" in af:
        return "knights_knaves"
    positional_markers = ("position", "chair", "floor", "carriage", "slot", "office", "spot", "room")
    if "integer" in af and not any(w in af for w in positional_markers):
        return "numeric"
    return "assignment"


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _solver_ir(ir: dict) -> dict:
    """Keep only fields consumed by ir_solver."""
    out = {
        "variables": ir.get("variables", {}),
        "all_different": ir.get("all_different", []),
        "constraints": ir.get("constraints", []),
    }
    if ir.get("objective"):
        out["objective"] = ir["objective"]
    return out


def _domain_values(dom: Any) -> Optional[set[int]]:
    """Return finite set of allowed ints for small domains, or None if large/invalid."""
    if isinstance(dom, dict) and isinstance(dom.get("values"), list) and all(_is_int(v) for v in dom["values"]):
        return set(dom["values"])
    if isinstance(dom, list) and len(dom) == 2 and _is_int(dom[0]) and _is_int(dom[1]) and dom[0] <= dom[1]:
        if dom[1] - dom[0] <= 500:
            return set(range(dom[0], dom[1] + 1))
    return None


def _const_int(node: ast.AST) -> Optional[int]:
    if isinstance(node, ast.Constant) and _is_int(node.value):
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and _is_int(node.operand.value)
    ):
        return -node.operand.value
    return None


def _is_bool_node(node: ast.AST) -> bool:
    return isinstance(node, (ast.Compare, ast.BoolOp)) or (
        isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)
    )


def _extract_speaker_var(node: ast.AST, var_names: set[str]) -> Optional[str]:
    """Match 'X', 'X == 1', '1 == X', 'X == 0', '0 == X' for truth-teller/liar LHS."""
    if isinstance(node, ast.Name) and node.id in var_names:
        return node.id
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq):
        lhs, rhs = node.left, node.comparators[0]
        if isinstance(lhs, ast.Name) and lhs.id in var_names and _const_int(rhs) in (0, 1):
            return lhs.id
        if isinstance(rhs, ast.Name) and rhs.id in var_names and _const_int(lhs) in (0, 1):
            return rhs.id
    return None


def formalize(
    problem: dict,
    feedback: Optional[str] = None,
    previous_ir: Optional[dict] = None,
    bad_constraints: Optional[set[str]] = None,
) -> dict:
    """Ask the model for an IR encoding of the problem using the routed prompt."""
    family = classify_puzzle(problem)
    template = PROMPTS[family]
    if feedback:
        prev = ""
        if previous_ir:
            cleaned_prev = dict(previous_ir)
            if bad_constraints and isinstance(cleaned_prev.get("constraints"), list):
                kept = [c for c in cleaned_prev["constraints"] if c not in bad_constraints]
                cleaned_prev["constraints"] = kept
            prev = f"\nPrevious IR (broken constraints already removed):\n{json.dumps(cleaned_prev, ensure_ascii=False)}\n"
        fb = (
            f"\nYour previous IR was REJECTED for these exact errors:\n{feedback}{prev}"
            "Return a complete corrected IR fixing EVERY error above, and replacing any removed constraints with valid ones.\n"
        )
    else:
        fb = ""
    prompt = template.format(ir_spec=BASE_IR_SPEC, text=problem["text"], feedback=fb)
    parsed, raw = llm.ask_json(prompt, IRModel, system=SYSTEM)
    data = parsed.model_dump(exclude_none=True)
    if data.get("objective") == {}:
        data.pop("objective", None)
    return data


def _validate_ir_with_bad(ir: dict, problem: Optional[dict] = None) -> tuple[list[str], set[str]]:
    """Validate IR and also return any specific broken constraint strings so retry won't copy-paste them."""
    errors: list[str] = []
    bad_constraints: set[str] = set()

    if not isinstance(ir, dict):
        return ["IR must be a JSON object."], bad_constraints
    variables = ir.get("variables")
    if not isinstance(variables, dict) or not variables:
        return ["Missing or empty 'variables' dictionary."], bad_constraints

    # 1. Validate variable names and domains
    for var_name, domain in variables.items():
        if not isinstance(var_name, str) or not var_name.isidentifier() or keyword.iskeyword(var_name):
            errors.append(
                f"Invalid variable name '{var_name}': use only letters, digits, underscores (no spaces or keywords)."
            )
            continue
        if isinstance(domain, list):
            if len(domain) != 2:
                if len(domain) > 2 and all(_is_int(v) for v in domain):
                    lo, hi = min(domain), max(domain)
                    if sorted(set(domain)) == list(range(lo, hi + 1)):
                        errors.append(
                            f"Domain for '{var_name}' lists {len(domain)} numbers {domain}. "
                            f"Use a 2-element range [{lo}, {hi}]."
                        )
                    else:
                        errors.append(
                            f"Domain for '{var_name}' is {domain}. "
                            f"For non-consecutive values use {{\"values\": {domain}}}."
                        )
                else:
                    errors.append(
                        f"Domain for '{var_name}' must be [min, max] (2 integers) or {{\"values\": [int, ...]}}. Got: {domain}."
                    )
            elif not (_is_int(domain[0]) and _is_int(domain[1])):
                errors.append(f"Domain limits for '{var_name}' must be integers, not strings/booleans. Got: {domain}.")
            elif domain[0] > domain[1]:
                errors.append(f"Domain for '{var_name}' has min > max: {domain}.")
        elif isinstance(domain, dict):
            vals = domain.get("values")
            if not isinstance(vals, list) or not vals:
                errors.append(f"Dictionary domain for '{var_name}' must have a non-empty 'values' list.")
            elif not all(_is_int(v) for v in vals):
                errors.append(f"All values in dictionary domain for '{var_name}' must be integers. Got: {vals}.")
            elif len(vals) == 2 and abs(vals[1] - vals[0]) >= 10:
                lo, hi = min(vals), max(vals)
                errors.append(
                    f"Domain for '{var_name}' is {{\"values\": {vals}}}, which allows ONLY the two numbers {lo} and {hi}. "
                    f"For a continuous range from {lo} to {hi}, use [{lo}, {hi}] without 'values'."
                )
            elif len(vals) > 12 and sorted(set(vals)) == list(range(min(vals), max(vals) + 1)):
                errors.append(
                    f"Domain for '{var_name}' lists {len(vals)} consecutive numbers. Use a range [{min(vals)}, {max(vals)}] instead."
                )
        else:
            errors.append(f"Invalid domain format for '{var_name}': {domain}.")

    # 1b. General check: explicit non-consecutive integer list in puzzle collapsed into a continuous range [a, b]
    if problem and not errors:
        text = problem.get("text", "")
        for m in re.finditer(r"(?<![:\d])(\d+(?:,\s*\d+)+\s+and\s+\d+)(?![:\d])", text):
            nums = [int(x) for x in re.findall(r"\d+", m.group(1))]
            if len(nums) >= 3:
                lo, hi = min(nums), max(nums)
                if sorted(set(nums)) != list(range(lo, hi + 1)):
                    bad_vars = [
                        vn for vn, d in variables.items()
                        if isinstance(d, list) and len(d) == 2 and d[0] <= lo and d[1] >= hi
                    ]
                    if len(bad_vars) >= len(nums):
                        errors.append(
                            f"Variables {bad_vars} use continuous range(s) instead of the exact discrete values {nums} "
                            f"from the puzzle. Set each domain to {{\"values\": {nums}}}."
                        )

    # 2. Validate all_different (unknown vars + pigeonhole check)
    all_diff = ir.get("all_different", [])
    if not isinstance(all_diff, list):
        errors.append("'all_different' must be a list of variable-name lists.")
    else:
        for grp in all_diff:
            if not isinstance(grp, list):
                errors.append(f"Each entry in 'all_different' must be a list of variable names. Got: {grp}.")
                continue
            unknown = [g for g in grp if g not in variables]
            if unknown:
                errors.append(f"'all_different' references undeclared variable(s): {unknown}.")
                continue
            if len(set(grp)) != len(grp):
                errors.append(f"'all_different' group contains duplicate variable names: {grp}.")
                continue
            if not errors:
                dom_sets = [_domain_values(variables[g]) for g in grp]
                if all(s is not None for s in dom_sets):
                    union_vals = set().union(*dom_sets)
                    if len(union_vals) < len(grp):
                        errors.append(
                            f"'all_different' group {grp} has {len(grp)} variables but only {len(union_vals)} distinct values "
                            f"in their domains ({sorted(union_vals)}). Set 'all_different' to []."
                        )

    # 3. Validate objective (catch hallucinated objective on non-optimisation puzzles)
    obj = ir.get("objective")
    if obj is not None:
        if problem and "objective" not in problem.get("answer_format", "").lower():
            errors.append("This puzzle is NOT an optimisation problem. Set 'objective' to null.")
        elif not isinstance(obj, dict) or len(obj) != 1:
            errors.append("'objective' must be {\"maximize\": \"<expr>\"} or {\"minimize\": \"<expr>\"}, or null.")
        else:
            (sense, expr), = obj.items()
            if sense not in ("maximize", "minimize") or not isinstance(expr, str) or not expr.strip():
                errors.append("'objective' key must be 'maximize' or 'minimize' with a non-empty expression string.")

    # 4. Validate constraint syntax & common LLM AST pitfalls
    constraints = ir.get("constraints", [])
    parsed_trees: list[tuple[str, ast.Expression]] = []
    if not isinstance(constraints, list):
        errors.append("'constraints' must be a list of expression strings.")
    else:
        for c in constraints:
            if not isinstance(c, str) or not c.strip():
                errors.append(f"Each constraint must be a non-empty string. Got: {c!r}.")
                continue
            try:
                tree = ast.parse(c, mode="eval")
            except SyntaxError as e:
                errors.append(f"Syntax error in constraint '{c}': {e.msg}.")
                bad_constraints.add(c)
                continue
            parsed_trees.append((c, tree))

            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    fname = node.func.id if isinstance(node.func, ast.Name) else "function"
                    if fname != "abs":
                        errors.append(
                            f"Unsupported function '{fname}()' in '{c}'. Only abs() is allowed. "
                            "Replace min()/max() with pairwise '<'/'>' comparisons, and sum() with '+'."
                        )
                        bad_constraints.add(c)
                if isinstance(node, ast.Compare):
                    if len(node.ops) > 1 and any(isinstance(op, (ast.Eq, ast.NotEq)) for op in node.ops):
                        errors.append(
                            f"Chained comparison with '=='/'!=' in '{c}'. "
                            "Wrap the right-hand comparison in parentheses, e.g. '(X == 1) == ((A + B) == 3)'."
                        )
                        bad_constraints.add(c)
                    # Catch comparing a boolean expression (0/1) against an int outside {0, 1} (e.g. (sum == 0) <= 2)
                    if len(node.ops) == 1:
                        l_node, r_node = node.left, node.comparators[0]
                        l_const, r_const = _const_int(l_node), _const_int(r_node)
                        if (_is_bool_node(l_node) and r_const is not None and r_const not in (0, 1)) or (
                            _is_bool_node(r_node) and l_const is not None and l_const not in (0, 1)
                        ):
                            bad_val = r_const if r_const is not None else l_const
                            errors.append(
                                f"Logic bug in '{c}': comparing a boolean (0/1) expression against {bad_val} is always true/false. "
                                f"To count false/knave items, sum '(Var == 0)' terms directly: '(A == 0) + (B == 0) + ... <= {bad_val}'."
                            )
                            bad_constraints.add(c)
                if isinstance(node, ast.BoolOp):
                    for val in node.values:
                        if (
                            isinstance(val, ast.Compare)
                            and len(val.ops) == 1
                            and isinstance(val.ops[0], ast.Eq)
                            and isinstance(val.left, ast.Name)
                            and isinstance(val.comparators[0], (ast.Compare, ast.UnaryOp, ast.BoolOp))
                        ):
                            errors.append(
                                f"Operator precedence bug in '{c}': '==' binds tighter than 'and'/'or'. "
                                f"Wrap the ENTIRE right-hand side in parentheses: '({val.left.id} == 1) == ((...) and/or (...))'."
                            )
                            bad_constraints.add(c)

            body = tree.body
            if isinstance(body, ast.Compare) and len(body.ops) == 1 and isinstance(body.ops[0], ast.Eq):
                lhs, rhs = body.left, body.comparators[0]
                var_check, val_check = None, None
                if isinstance(lhs, ast.Name) and _const_int(rhs) is not None:
                    var_check, val_check = lhs.id, _const_int(rhs)
                elif isinstance(rhs, ast.Name) and _const_int(lhs) is not None:
                    var_check, val_check = rhs.id, _const_int(lhs)
                if var_check in variables and val_check is not None:
                    dom_vals = _domain_values(variables[var_check])
                    if dom_vals is not None and val_check not in dom_vals:
                        map_hint = f" Using mapping {ir['mapping']}," if ir.get("mapping") else ""
                        errors.append(
                            f"Constraint '{c}' is INVALID because '{var_check}' has domain {variables[var_check]} "
                            f"and cannot equal {val_check}.{map_hint} replace it with valid index values from {variables[var_check]} "
                            f"(e.g. '({var_check} == i) or ({var_check} == j)')."
                        )
                        bad_constraints.add(c)

    # 4b. General check for knights & knaves puzzles
    if not errors and parsed_trees and problem and classify_puzzle(problem) == "knights_knaves":
        var_set = set(variables.keys())
        speakers_seen: set[str] = set()
        for c, tree in parsed_trees:
            body = tree.body
            if isinstance(body, ast.Compare) and len(body.ops) == 1 and isinstance(body.ops[0], ast.Eq):
                sp = _extract_speaker_var(body.left, var_set) or _extract_speaker_var(body.comparators[0], var_set)
                if sp:
                    speakers_seen.add(sp)
                    continue
            errors.append(
                f"Constraint '{c}' is not bound to a speaker. Every statement S by person X must be '(X == 1) == (S)'."
            )
            bad_constraints.add(c)
        missing_speakers = [v for v in variables if v not in speakers_seen]
        if missing_speakers and not errors:
            errors.append(
                f"Missing speaker equivalence constraints for: {missing_speakers}. "
                "Each person's statement S must be encoded as '(Person == 1) == (S)'."
            )

    if errors:
        return errors, bad_constraints

    # 5. Full semantic/expression check via ir_solver.build (+ objective expression)
    clean_ir = _solver_ir(ir)
    try:
        zv, cons, conv = ir_solver.build(clean_ir)
        if clean_ir.get("objective"):
            (_, expr), = clean_ir["objective"].items()
            conv(ast.parse(expr, mode="eval"))
    except (ValueError, SyntaxError) as e:
        errors.append(str(e))
    except Exception as e:
        errors.append(f"Unexpected error during IR build: {e}")

    return errors, bad_constraints


def validate_ir(ir: dict, problem: Optional[dict] = None) -> list[str]:
    """Return a list of human-readable error messages; an empty list means the IR is valid."""
    errors, _ = _validate_ir_with_bad(ir, problem=problem)
    return errors


def run_solver(ir: dict) -> dict:
    """Run Z3 on the IR with limit=2 so 'unique' and 'multiple' can be told apart."""
    return ir_solver.solve(_solver_ir(ir), limit=2)


PRESENT_PROMPT = """A puzzle has been solved by a constraint solver. Rewrite the solver's result in the required
answer format. Do NOT solve the puzzle again - only translate the solver's assignment using the encoding/mapping.

Puzzle:
{text}

Encoding used by the solver:
{ir}

Solver assignment (variable -> value):
{assignment}

{answer_format}"""


def _match_label(raw: str, allowed_ci: dict[str, str]) -> Optional[str]:
    """Match an exact label or an unambiguous prefix abbreviation (e.g. 'Jan' -> 'January')."""
    low = raw.strip().lower()
    if low in allowed_ci:
        return allowed_ci[low]
    if len(low) >= 3:
        matches = [v for k, v in allowed_ci.items() if k.startswith(low)]
        if len(matches) == 1:
            return matches[0]
    return None


def _try_deterministic_present(problem: dict, ir: dict, result: dict) -> Optional[dict]:
    """Deterministically format flat key->value solutions when the mapping is unambiguous."""
    if result["status"] not in ("unique", "multiple") or not result.get("solutions"):
        return None
    af = problem.get("answer_format", "")
    m = re.search(r"maps each of\s+(.+?)\s+to\s+(.+)", af, flags=re.IGNORECASE)
    if not m:
        return None

    keys = re.findall(r'"([^"]+)"', m.group(1))
    rhs = m.group(2)
    sol = result["solutions"][0]
    sol_ci = {k.lower(): v for k, v in sol.items()}
    if not keys or not all(k.lower() in sol_ci for k in keys):
        return None

    allowed_labels = re.findall(r'"([^"]+)"', rhs)

    # Case 1: direct integer values (ages, positions, weights, years, digits)
    if "integer" in rhs.lower() and not allowed_labels:
        return {k: int(sol_ci[k.lower()]) for k in keys}

    # Case 2: categorical values decoded via IR's "mapping" (or standard 0/1 knights & knaves)
    if allowed_labels:
        allowed_ci = {lbl.lower(): lbl for lbl in allowed_labels}
        int_to_label: dict[int, str] = {}

        raw_map = ir.get("mapping") or {}
        if isinstance(raw_map, dict):
            for mk, mv in raw_map.items():
                ms_k, ms_v = str(mk).strip(), str(mv).strip()
                if re.fullmatch(r"-?\d+", ms_k):
                    lbl = _match_label(ms_v, allowed_ci)
                    if lbl:
                        int_to_label[int(ms_k)] = lbl
                elif re.fullmatch(r"-?\d+", ms_v):
                    lbl = _match_label(ms_k, allowed_ci)
                    if lbl:
                        int_to_label[int(ms_v)] = lbl

        if set(allowed_ci.keys()) == {"knight", "knave"} and not int_to_label:
            int_to_label = {0: allowed_ci["knave"], 1: allowed_ci["knight"]}

        if all(sol_ci[k.lower()] in int_to_label for k in keys):
            return {k: int_to_label[sol_ci[k.lower()]] for k in keys}

    return None


def present(problem: dict, ir: dict, result: dict) -> dict:
    """Turn the solver result into the required answer format.

    Uses deterministic decoding when the mapping is unambiguous; falls back to LLM otherwise.
    Status and objective are always taken from the solver, never from the model.
    """
    status = result["status"]
    if status == "none":
        return Answer(status="none").model_dump()

    det = _try_deterministic_present(problem, ir, result)
    if det is not None:
        return Answer(status=status, solution=det, objective=result.get("objective")).model_dump()

    prompt = PRESENT_PROMPT.format(
        text=problem["text"],
        ir=json.dumps(ir, ensure_ascii=False),
        assignment=json.dumps(result["solutions"][0], ensure_ascii=False),
        answer_format=problem["answer_format"],
    )
    parsed, raw = llm.ask_json(prompt, Answer)
    return Answer(status=status, solution=parsed.solution, objective=result.get("objective")).model_dump()


def solve(problem: dict) -> dict:
    """Returns {"answer": <Answer as dict>, "trace": {...}}. Raise HybridError if no answer can be produced."""
    trace = {"attempts": [], "family": classify_puzzle(problem)}

    ir = formalize(problem)
    errors, bad_constraints = _validate_ir_with_bad(ir, problem=problem)
    trace["attempts"].append({"ir": ir, "errors": errors})

    # ONE retry with feedback if IR is invalid
    if errors:
        feedback_text = "- " + "\n- ".join(errors)
        ir = formalize(problem, feedback=feedback_text, previous_ir=ir, bad_constraints=bad_constraints)
        errors, _ = _validate_ir_with_bad(ir, problem=problem)
        trace["attempts"].append({"ir": ir, "errors": errors})
        if errors:
            raise HybridError("invalid IR after retry: " + "; ".join(errors))

    try:
        result = run_solver(ir)
    except ValueError as e:
        raise HybridError(f"solver rejected the IR: {e}") from e

    trace["solver"] = {
        "status": result["status"],
        "n_solutions": len(result["solutions"]),
        "objective": result.get("objective"),
        "first_solution": result["solutions"][0] if result["solutions"] else None,
    }

    answer = present(problem, ir, result)
    return {"answer": answer, "trace": trace}
