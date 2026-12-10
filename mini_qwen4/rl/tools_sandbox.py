from __future__ import annotations

import ast
import json
import math
import operator
import re
from typing import Any, Dict, List, Tuple

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", flags=re.S)

_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_SAFE_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "pow": pow,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "ceil": math.ceil,
    "floor": math.floor,
}
_SAFE_CONSTS = {"pi": math.pi, "e": math.e}

_WEATHER_DB = {
    "北京": {"city": "北京", "condition": "晴", "temp_c": 18, "humidity": "35%"},
    "上海": {"city": "上海", "condition": "多云", "temp_c": 22, "humidity": "62%"},
    "广州": {"city": "广州", "condition": "阵雨", "temp_c": 27, "humidity": "78%"},
    "深圳": {"city": "深圳", "condition": "多云", "temp_c": 26, "humidity": "72%"},
    "杭州": {"city": "杭州", "condition": "小雨", "temp_c": 19, "humidity": "70%"},
    "成都": {"city": "成都", "condition": "阴", "temp_c": 17, "humidity": "68%"},
    "武汉": {"city": "武汉", "condition": "晴", "temp_c": 21, "humidity": "50%"},
    "南京": {"city": "南京", "condition": "晴", "temp_c": 20, "humidity": "48%"},
    "西安": {"city": "西安", "condition": "多云", "temp_c": 16, "humidity": "42%"},
    "东京": {"city": "东京", "condition": "晴", "temp_c": 15, "humidity": "45%"},
    "纽约": {"city": "纽约", "condition": "多云", "temp_c": 12, "humidity": "55%"},
    "伦敦": {"city": "伦敦", "condition": "小雨", "temp_c": 11, "humidity": "80%"},
}

_TIME_DB = {
    "北京": "2026-12-10 14:30:00 (UTC+8)",
    "上海": "2026-12-10 14:30:00 (UTC+8)",
    "东京": "2026-12-10 15:30:00 (UTC+9)",
    "伦敦": "2026-12-10 06:30:00 (UTC+0)",
    "纽约": "2026-12-10 01:30:00 (UTC-5)",
}


def safe_eval_math(expression: str) -> str:
    expr = str(expression).strip()
    expr = expr.replace("×", "*").replace("÷", "/").replace("^", "**").replace("（", "(").replace("）", ")")
    if not expr or len(expr) > 200:
        raise ValueError("Expression empty or too long")
    node = ast.parse(expr, mode="eval").body

    def _eval(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.Name) and n.id in _SAFE_CONSTS:
            return _SAFE_CONSTS[n.id]
        if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_UNARYOPS:
            return _SAFE_UNARYOPS[type(n.op)](_eval(n.operand))
        if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_BINOPS:
            left = _eval(n.left)
            right = _eval(n.right)
            if isinstance(n.op, ast.Pow) and abs(right) > 500:
                raise ValueError("Exponent too large")
            return _SAFE_BINOPS[type(n.op)](left, right)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _SAFE_FUNCS:
            args = [_eval(a) for a in n.args]
            return _SAFE_FUNCS[n.func.id](*args)
        raise ValueError(f"Unsupported AST node: {type(n).__name__}")

    val = _eval(node)
    if isinstance(val, float):
        if abs(val - round(val)) < 1e-9 and abs(val) < 1e15:
            return str(int(round(val)))
        return f"{val:.6f}".rstrip("0").rstrip(".")
    return str(val)


def safe_convert_unit(value: Any, from_unit: Any, to_unit: Any) -> str:
    if value is None or isinstance(value, bool):
        raise ValueError("Missing required numeric parameter: value")
    v = float(value)
    fu = str(from_unit or "").strip().lower()
    tu = str(to_unit or "").strip().lower()
    if not fu or not tu:
        raise ValueError("Missing required parameters: from_unit and to_unit")
    if fu == tu:
        res = v
    elif fu in {"c", "celsius", "摄氏度"} and tu in {"f", "fahrenheit", "华氏度"}:
        res = v * 9.0 / 5.0 + 32.0
    elif fu in {"f", "fahrenheit", "华氏度"} and tu in {"c", "celsius", "摄氏度"}:
        res = (v - 32.0) * 5.0 / 9.0
    elif fu in {"km", "千米", "公里"} and tu in {"m", "米"}:
        res = v * 1000.0
    elif fu in {"m", "米"} and tu in {"km", "千米", "公里"}:
        res = v / 1000.0
    elif fu in {"kg", "千克", "公斤"} and tu in {"g", "克"}:
        res = v * 1000.0
    elif fu in {"kg", "千克", "公斤"} and tu in {"lb", "磅"}:
        res = v * 2.20462
    else:
        raise ValueError(f"Unsupported unit conversion: {from_unit} -> {to_unit}")
    if abs(res - round(res)) < 1e-6:
        return str(int(round(res)))
    return f"{res:.2f}".rstrip("0").rstrip(".")


def parse_tool_calls(text: str) -> Tuple[List[Dict[str, Any]], int]:
    """
    Extract all `<tool_call>{...}</tool_call>` blocks.
    Returns `(valid_calls, malformed_count)`.
    """
    valid: List[Dict[str, Any]] = []
    malformed = 0
    for raw in TOOL_CALL_RE.findall(text or ""):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and isinstance(obj.get("name"), str) and isinstance(obj.get("arguments"), dict):
                valid.append(obj)
            else:
                malformed += 1
        except Exception:
            malformed += 1
    return valid, malformed


def execute_tool_call(call: Dict[str, Any]) -> Tuple[bool, str]:
    """
    Execute one parsed tool call inside a STRICT schema-validated deterministic sandbox.
    Missing required parameters or unexpected argument keys ALWAYS return `(False, error)`
    to prevent RL reward hacking!
    """
    name = str(call.get("name", "")).strip()
    args = call.get("arguments")
    if not isinstance(args, dict):
        return False, json.dumps({"error": "arguments must be a JSON object"}, ensure_ascii=False)
    try:
        if name == "calculate_math":
            if "expression" not in args or not str(args["expression"]).strip():
                return False, json.dumps({"error": "Missing required argument 'expression'"}, ensure_ascii=False)
            extra = set(args.keys()) - {"expression"}
            if extra:
                return False, json.dumps({"error": f"Unexpected arguments: {sorted(extra)}"}, ensure_ascii=False)
            expr = str(args["expression"]).strip()
            res = safe_eval_math(expr)
            return True, json.dumps({"expression": expr, "result": res}, ensure_ascii=False)

        if name == "get_current_weather":
            if "location" not in args or not str(args["location"]).strip():
                return False, json.dumps({"error": "Missing required argument 'location'"}, ensure_ascii=False)
            extra = set(args.keys()) - {"location"}
            if extra:
                return False, json.dumps({"error": f"Unexpected arguments: {sorted(extra)}"}, ensure_ascii=False)
            loc = str(args["location"]).strip()
            for city, info in _WEATHER_DB.items():
                if city in loc or loc in city:
                    return True, json.dumps(info, ensure_ascii=False)
            return True, json.dumps({"city": loc, "condition": "晴", "temp_c": 20, "humidity": "50%"}, ensure_ascii=False)

        if name == "convert_unit":
            required = {"value", "from_unit", "to_unit"}
            missing = required - set(args.keys())
            extra = set(args.keys()) - required
            if missing:
                return False, json.dumps({"error": f"Missing required arguments: {sorted(missing)}"}, ensure_ascii=False)
            if extra:
                return False, json.dumps({"error": f"Unexpected arguments: {sorted(extra)}"}, ensure_ascii=False)
            res = safe_convert_unit(args["value"], args["from_unit"], args["to_unit"])
            return True, json.dumps({"result": res, "unit": str(args["to_unit"])}, ensure_ascii=False)

        if name == "get_current_time":
            loc_val = args.get("location", args.get("timezone"))
            if not loc_val or not str(loc_val).strip():
                return False, json.dumps({"error": "Missing required argument 'location'"}, ensure_ascii=False)
            extra = set(args.keys()) - {"location", "timezone"}
            if extra:
                return False, json.dumps({"error": f"Unexpected arguments: {sorted(extra)}"}, ensure_ascii=False)
            tz = str(loc_val).strip()
            for city, tstr in _TIME_DB.items():
                if city in tz:
                    return True, json.dumps({"location": city, "time": tstr}, ensure_ascii=False)
            return True, json.dumps({"location": tz, "time": "2026-12-10 14:30:00 (UTC+8)"}, ensure_ascii=False)

        return False, json.dumps({"error": f"Unknown tool: {name}"}, ensure_ascii=False)
    except Exception as exc:
        return False, json.dumps({"error": str(exc)}, ensure_ascii=False)
