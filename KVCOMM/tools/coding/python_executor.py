import ast
import astunparse
from typing import List

from KVCOMM.tools.coding.executor_utils import function_with_timeout
from KVCOMM.tools.coding.executor_types import ExecuteResult, Executor
import multiprocessing as mp
import re
import textwrap
import traceback
import queue

def get_call_str(assert_statement: str) -> str:
    ast_parsed = ast.parse(assert_statement)
    try:
        call_str = ast_parsed.body[0].test.left               
    except:
        call_str = ast_parsed.body[0].test               

    return astunparse.unparse(call_str).strip()

def get_output(func: str, assert_statement: str, timeout: int = 5) -> str:
    try:
        exec(f"from typing import *\n{func}", globals())
        func_call = get_call_str(assert_statement)
        output = function_with_timeout(eval, (func_call, globals()), timeout)
        return output
    except TimeoutError:
        return "TIMEOUT"
    except Exception as e:
        return str(e)












_PYTHON_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)


def extract_executable_python(text: str, require_code_block: bool = False) -> str:
    """Extract executable Python from model output."""
    if not isinstance(text, str):
        return ""

    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = re.sub(r"</?think>", "", cleaned, flags=re.IGNORECASE)

    matches = _PYTHON_BLOCK_RE.findall(cleaned)
    if matches:
        return textwrap.dedent(matches[-1]).strip()

    if require_code_block:
        return ""

    return textwrap.dedent(cleaned).strip()


def execute_code_get_return(code: str, timeout: int = 5, require_code_block: bool = False):
    """在子进程执行 code，超过 timeout 秒直接终止，并返回 answer 变量（或错误信息）。"""
    code = extract_executable_python(code, require_code_block=require_code_block)
    if require_code_block and not code:
        return "No executable Python code block found."
    if not code:
        return "No executable Python code found."

    def _runner(q):
        local_vars = {}
        try:

            exec(textwrap.dedent(code), {}, local_vars)
            if "answer" not in local_vars:
                q.put("No variable is named answer.")
                return
            res = local_vars.get("answer")

            if callable(res):
                res = res()

            q.put(res)
        except Exception:

            q.put(f"Error occurred:\n{traceback.format_exc()}")

    q = mp.Queue()
    p = mp.Process(target=_runner, args=(q,))
    p.start()

    try:

        result = q.get(timeout=timeout)
    except queue.Empty:
        p.terminate()
        p.join()
        return f"Timeout (> {timeout}s)"
    else:
        p.join()
        return result

class PyExecutor(Executor):
    def execute(self, func: str, tests: List[str], timeout: int = 5, verbose: bool = True) -> ExecuteResult:

        imports = 'from typing import *'
        func_test_list = [f'{imports}\n{func}\n{test}' for test in tests]


        success_tests = []
        failed_tests = []
        is_passing = True
        num_tests = len(func_test_list)
        for i in range(num_tests):
            try:
                function_with_timeout(exec, (func_test_list[i], globals()), timeout)
                success_tests.append(tests[i])
            except Exception:
                output = get_output(func, tests[i], timeout=timeout)
                failed_tests.append(f"{tests[i]} # output: {output}")
                is_passing = False

        state = [test in success_tests for test in tests]

        feedback = "Tests passed:\n" + "\n".join(success_tests) + "\n\nTests failed:"
        feedback += "\n" + "\n".join(failed_tests)
        return is_passing, feedback, tuple(state)

    def evaluate(self, name: str, func: str, test: str, timeout: int = 5) -> bool:
        """
        Evaluates the implementation on Human-Eval Python.

        probably should be written in a dataset-agnostic way but not now
        """

        code = f"""{func}

{test}

check({name})
    """
        try:
            function_with_timeout(exec, (code, globals()), timeout)
            return True
        except Exception:
            return False

