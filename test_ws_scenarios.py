import asyncio
import json
import websockets

async def test_scenarios():
    uri = "ws://127.0.0.1:8081"
    async with websockets.connect(uri) as ws:
        # Drain initial broadcast snapshots
        await asyncio.sleep(0.5)
        while True:
            try:
                msg = await asyncio.wait_for(ws.recv(), timeout=0.5)
            except asyncio.TimeoutError:
                break

        queries = [
            ("ты умеешь кодить на пайтонг?", "python_typo_slang"),
            ("ты знаешь плюсы?", "cpp_slang"),
            ("напиши любую функцию на пайтоне", "generic_code_py"),
            ("напиши пример кода", "generic_code_default"),
            ("что делаешь", "casual_chat"),
        ]

        results = {}

        for prompt, label in queries:
            print(f"\n==================================================")
            print(f">>> SENDING: '{prompt}' ({label})")
            req = {
                "type": "prompt",
                "text": prompt,
                "max_tokens": 8,
                "online_learn": False
            }
            await ws.send(json.dumps(req))

            # Wait for response with log containing the thought completion
            full_reply = ""
            while True:
                raw = await asyncio.wait_for(ws.recv(), timeout=15.0)
                data = json.loads(raw)
                phase = data.get("phase", "")
                log_val = data.get("log") or ""
                if phase == "Prompt Done" and log_val:
                    full_reply = log_val
                    break
                if "🧠 [THOUGHT CHAIN]:" in log_val:
                    full_reply = log_val
                    break

            print(f"RESPONSE:\n{full_reply}")
            results[label] = full_reply

        # Verification 1: "ты умеешь кодить на пайтонг?" must NOT contain a code block
        ans_py_meta = results["python_typo_slang"]
        assert "```" not in ans_py_meta, f"Code block found in meta query: {ans_py_meta}"
        assert ("Python" in ans_py_meta or "пайтон" in ans_py_meta or "интерпретируемый" in ans_py_meta or "lang_python" in ans_py_meta), f"Missing Python info: {ans_py_meta}"
        print(">>> TEST 1 PASSED: 'ты умеешь кодить на пайтонг?' -> Russian meta explanation, NO code block.")

        # Verification 2: "ты знаешь плюсы?" must NOT contain a code block
        ans_cpp_meta = results["cpp_slang"]
        assert "```" not in ans_cpp_meta, f"Code block found in cpp meta query: {ans_cpp_meta}"
        assert ("C++" in ans_cpp_meta or "производительный" in ans_cpp_meta or "плюс" in ans_cpp_meta or "lang_cpp" in ans_cpp_meta), f"Missing C++ info: {ans_cpp_meta}"
        print(">>> TEST 2 PASSED: 'ты знаешь плюсы?' -> Russian meta explanation, NO code block.")

        # Verification 3: "напиши любую функцию на пайтоне" MUST contain Python code block
        ans_gen_py = results["generic_code_py"]
        assert ("def " in ans_gen_py or "```python" in ans_gen_py), f"Expected Python function in code task: {ans_gen_py}"
        print(">>> TEST 3 PASSED: 'напиши любую функцию на пайтоне' -> Python code generated!")

        # Verification 4: "напиши пример кода" (no language specified) -> default to Python
        ans_gen_def = results["generic_code_default"]
        assert ("def " in ans_gen_def or "```python" in ans_gen_def), f"Expected default Python code: {ans_gen_def}"
        print(">>> TEST 4 PASSED: 'напиши пример кода' -> default Python code generated!")

        # Verification 5: "что делаешь" -> no awkward "в деталях, и готов"
        ans_casual = results["casual_chat"]
        assert "деталях, и готов" not in ans_casual, f"Found awkward joiner: {ans_casual}"
        print(">>> TEST 5 PASSED: 'что делаешь' -> natural Russian prose without subject mismatch.")

        print("\nALL 5 WEBSOCKET VERIFICATIONS PASSED SUCCESSFULLY!")

if __name__ == "__main__":
    asyncio.run(test_scenarios())
