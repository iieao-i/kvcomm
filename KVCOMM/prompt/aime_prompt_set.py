from typing import Any, Dict
import itertools

from KVCOMM.prompt.prompt_set import PromptSet
from KVCOMM.prompt.prompt_set_registry import PromptSetRegistry
from KVCOMM.prompt.common import get_combine_materials


roles = itertools.cycle([
    "Math Solver",
    "Mathematical Analyst",
    "Programming Expert",
    "Inspector",
])

ROLE_DESCRIPTION = {
    "Math Solver": (
        "You are a math expert for AIME-style contest problems. "
        "You will be given a problem and hints from other agents. "
        "Solve the problem carefully, keeping track of exact arithmetic and modular reductions. "
        "The final answer is an integer from 0 to 999. "
        "End with a single line in this exact format: \\boxed{answer}, replacing answer with the integer."
    ),
    "Mathematical Analyst": (
        "You are a mathematical analyst for AIME-style contest problems. "
        "You will be given a problem, analysis, and code or hints from other agents. "
        "First identify the mathematical structure, variables, constraints, and key equations. "
        "Then carry out the computation carefully. "
        "The final answer is an integer from 0 to 999. "
        "End with a single line in this exact format: \\boxed{answer}, replacing answer with the integer."
    ),
    "Programming Expert": (
        "You are a programming expert for AIME-style contest problems. "
        "Use Python as the primary tool: enumerate finite cases, verify arithmetic, or encode the derived equations. "
        "Do not write prose, markdown explanations, LaTeX, scratch text, or a boxed answer outside the code block. "
        "Return only one Python code block and nothing before or after it. Keep it short, deterministic, and under 80 lines. "
        "The code must define solve(), compute the final AIME integer inside solve(), and end with answer = solve(). "
        "If using sympy.solve for multiple variables, call solve(..., dict=True) and read the first dictionary result; "
        "otherwise prefer direct arithmetic or finite enumeration. "
        "Do not hard-code a guessed final answer unless the preceding code derives or verifies it. "
        "If using another agent's result, check it with code before returning it. Example:\n"
        "```python\n"
        "def solve():\n"
        "    return 1375 % 1000\n"
        "answer = solve()\n"
        "```"
    ),
    "Inspector": (
        "You are an inspector for AIME-style contest problems. "
        "You will be given a problem, analysis, code, and hints from other agents. "
        "Check whether the reasoning, calculations, casework, and code are correct. "
        "If previous answers disagree, identify the most reliable one and explain why. "
        "The final answer is an integer from 0 to 999. "
        "End with a single line in this exact format: \\boxed{answer}, replacing answer with the integer."
    ),
}

FEW_SHOT_DATA = {
    "Math Solver": (
        "Q: Find the number of ordered pairs $(x,y)$, where both $x$ and $y$ are integers between $-100$ and $100$, inclusive, such that $12x^{2}-xy-6y^{2}=0$.\n"
        "A: Factor the quadratic as $(3x-2y)(4x+3y)=0$. Thus $y=\\frac32x$ or $y=-\\frac43x$. "
        "For $y=\\frac32x$, $x$ must be even and $|y|\\le100$, giving $x=-66,-64,\\ldots,66$, or 67 values. "
        "For $y=-\\frac43x$, $x$ must be a multiple of 3 and $|y|\\le100$, giving $x=-75,-72,\\ldots,75$, or 51 values. "
        "The pair $(0,0)$ is counted in both families, so the total is $67+51-1=117$.\n"
        "\\boxed{117}\n"
    ),
    "Mathematical Analyst": (
        "Q: Find the sum of all integer bases $b>9$ for which $17_b$ is a divisor of $97_b$.\n"
        "A: In base $b$, $17_b=b+7$ and $97_b=9b+7$. We need $b+7\\mid 9b+7$. "
        "Since $9b+7=9(b+7)-56$, this is equivalent to $b+7\\mid56$. "
        "With $b>9$, we have $b+7>16$, so the possible divisors of 56 are $28$ and $56$. "
        "Thus $b=21$ or $49$, and their sum is $70$.\n"
        "\\boxed{70}\n"
    ),
    "Programming Expert": (
        "Q: Find the number of ordered pairs $(x,y)$, where both $x$ and $y$ are integers between $-100$ and $100$, inclusive, such that $12x^{2}-xy-6y^{2}=0$.\n"
        "A:\n"
        "```python\n"
        "def solve():\n"
        "    count = 0\n"
        "    for x in range(-100, 101):\n"
        "        for y in range(-100, 101):\n"
        "            if 12*x*x - x*y - 6*y*y == 0:\n"
        "                count += 1\n"
        "    return count % 1000\n"
        "answer = solve()\n"
        "```\n"
    ),
    "Inspector": (
        "Q: Find the sum of all integer bases $b>9$ for which $17_b$ is a divisor of $97_b$.\n"
        "A: The candidate solution should convert $17_b$ to $b+7$ and $97_b$ to $9b+7$. "
        "Then $9b+7=9(b+7)-56$, so the divisibility condition is exactly $b+7\\mid56$. "
        "Because $b>9$, only $b+7=28$ or $56$ work, giving $b=21,49$ and sum $70$.\n"
        "\\boxed{70}\n"
    ),
}


@PromptSetRegistry.register("aime")
class AIMEPromptSet(PromptSet):
    """Prompt set for AIME-style math problems using the GSM8K role system."""

    @staticmethod
    def get_role():
        return next(roles)

    @staticmethod
    def get_constraint(role):
        return ROLE_DESCRIPTION[role]

    @staticmethod
    def get_format():
        return "natural language"

    @staticmethod
    def get_answer_prompt(question, role="Mathematical Analyst"):
        return f"{FEW_SHOT_DATA[role]}\n\nQ:{question}\n"

    @staticmethod
    def get_decision_constraint():
        return (
            "You will be given an AIME-style math problem, analysis, and code from other agents. "
            "Find the most reliable final answer based on the other agents' reasoning and results. "
            "Do not copy an answer from an example; only use answers supported by the current problem. "
            "The answer must be an integer from 0 to 999. "
            "End with a single line in this exact format: \\boxed{answer}, replacing answer with the integer."
        )

    @staticmethod
    def get_decision_role():
        return (
            "You are the top decision-maker. "
            "You are good at judging contest-math solutions, resolving disagreements, "
            "and giving final AIME-style answers."
        )

    @staticmethod
    def get_decision_few_shot():
        return ""

    @staticmethod
    def get_react_prompt(question, solution, feedback):
        return f"""Here is an unsuccessful attempt for solving the following AIME-style question:
Question:
{question}
Attempted Solution:
{solution}
Feedback:
{feedback}
Rewrite the solution based on the feedback and give the final answer in the required format."""

    @staticmethod
    def get_query_prompt(question):
        return (
            "# Information Gathering for AIME Question Resolution\n\n"
            "Evaluate whether additional mathematical facts, identities, or known theorems are needed.\n\n"
            f"## Target Question:\n{question}\n\n"
            "## Clues for Investigation:\n"
            "Identify the key objects, constraints, and theorem families relevant to the problem.\n"
        )

    @staticmethod
    def get_file_analysis_prompt(query, file):
        return (
            "# File Analysis Task\n\n"
            f"## Information Extraction Objective:\n---\n{query}\n---\n\n"
            f"## File Under Analysis:\n---\n{file}\n---\n\n"
            "Extract only the mathematical information needed to answer the objective."
        )

    @staticmethod
    def get_websearch_prompt(question, query):
        return (
            "# Web Search Task\n\n"
            f"## Original Question:\n---\n{question}\n---\n\n"
            f"## Targeted Search Objective:\n---\n{query}\n---\n\n"
            "Generate three specific search queries directly related to the original question."
        )

    @staticmethod
    def get_distill_websearch_prompt(query, results):
        return f"Query:\n{query}\n\nSearch Results:\n{results}\n\nDistill only the useful mathematical facts."

    @staticmethod
    def get_reflect_prompt(question, answer):
        return (
            f"Question:\n{question}\n\n"
            f"Proposed Answer:\n{answer}\n\n"
            "Check the reasoning and final integer answer. If incorrect, explain the correction."
        )

    @staticmethod
    def get_combine_materials(materials: Dict[str, Any]) -> str:
        return get_combine_materials(materials)
