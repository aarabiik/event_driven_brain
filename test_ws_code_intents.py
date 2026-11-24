import asyncio
import json
import websockets

async def test():
    uri = 'ws://127.0.0.1:8081'
    async with websockets.connect(uri) as ws:
        # 1. Test meta question: ты умеешь писать на пайтоне?
        print('=== TEST 1: ты умеешь писать на пайтоне? ===')
        await ws.send(json.dumps({'type': 'submit_prompt', 'text': 'ты умеешь писать на пайтоне?', 'online_learn': False, 'max_tokens': 35}))
        while True:
            raw = await asyncio.wait_for(ws.recv(), timeout=10)
            msg = json.loads(raw)
            if msg.get('phase') == 'Prompt Done':
                desc = msg.get('log', '')
                print('LOG 1:\n', desc)
                assert 'Two Sum' not in desc, 'Should not contain Two Sum!'
                assert '```' not in desc, 'Should not contain code block!'
                assert 'Python' in desc or 'интерпретируемый' in desc or 'пайтон' in desc.lower(), 'Should explain Python!'
                break

        # 2. Test meta question: что такое цикл for?
        print('\n=== TEST 2: что такое цикл for? ===')
        await ws.send(json.dumps({'type': 'submit_prompt', 'text': 'что такое цикл for?', 'online_learn': False, 'max_tokens': 35}))
        while True:
            raw = await asyncio.wait_for(ws.recv(), timeout=10)
            msg = json.loads(raw)
            if msg.get('phase') == 'Prompt Done':
                desc = msg.get('log', '')
                print('LOG 2:\n', desc)
                assert 'Two Sum' not in desc, 'Should not contain Two Sum!'
                assert '```' not in desc, 'Should not contain code block!'
                assert 'for' in desc or 'цикл' in desc, 'Should explain for loop!'
                break

        # 3. Test meta question: что такое переменная?
        print('\n=== TEST 3: что такое переменная? ===')
        await ws.send(json.dumps({'type': 'submit_prompt', 'text': 'что такое переменная?', 'online_learn': False, 'max_tokens': 35}))
        while True:
            raw = await asyncio.wait_for(ws.recv(), timeout=10)
            msg = json.loads(raw)
            if msg.get('phase') == 'Prompt Done':
                desc = msg.get('log', '')
                print('LOG 3:\n', desc)
                assert 'Two Sum' not in desc, 'Should not contain Two Sum!'
                assert '```' not in desc, 'Should not contain code block!'
                assert 'переменная' in desc or 'памяти' in desc, 'Should explain variable!'
                break

        # 4. Test code task: напиши Two Sum на Rust
        print('\n=== TEST 4: напиши Two Sum на Rust ===')
        await ws.send(json.dumps({'type': 'submit_prompt', 'text': 'напиши Two Sum на Rust', 'online_learn': False, 'max_tokens': 35}))
        while True:
            raw = await asyncio.wait_for(ws.recv(), timeout=10)
            msg = json.loads(raw)
            if msg.get('phase') == 'Prompt Done':
                desc = msg.get('log', '')
                print('LOG 4:\n', desc)
                assert '```' in desc, 'Should contain code block!'
                assert 'two_sum' in desc or 'Two Sum' in desc, 'Should contain Two Sum algorithm!'
                break

        # 5. Test atomic code composition: напиши функцию с циклом for на Python
        print('\n=== TEST 5: напиши функцию с циклом for на Python ===')
        await ws.send(json.dumps({'type': 'submit_prompt', 'text': 'напиши функцию с циклом for на Python', 'online_learn': False, 'max_tokens': 35}))
        while True:
            raw = await asyncio.wait_for(ws.recv(), timeout=10)
            msg = json.loads(raw)
            if msg.get('phase') == 'Prompt Done':
                desc = msg.get('log', '')
                print('LOG 5:\n', desc)
                assert '```' in desc, 'Should contain code block!'
                assert 'python' in desc.lower(), 'Should be Python code!'
                assert 'for' in desc, 'Should contain for loop!'
                break

        print('\n>>> ALL 5 WEBSOCKET TESTS PASSED PERFECTLY!')

if __name__ == '__main__':
    asyncio.run(test())
