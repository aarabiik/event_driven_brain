# COGNITIVE CODE CURRICULUM & INTEGRATION SPEC: RUST, PYTHON & C++
# Инструкция для агента:
# 1. Сохрани этот документ как `school_code_curriculum.md` в корень проекта `event_driven_brain`.
# 2. Реализуй парсер этого файла (`load_school_curriculum`), расширь словарь концептами программирования,
#    добавь режим дообучения `--train-school` (на базе `natural_mind.bin` + 20% речевых примеров против забывания)
#    и рендеринг блоков кода (`<pre><code>`) в `assets/visualizer.html`.
# 3. Прогони `cargo test`, обучи `school_mind.bin` и запусти визуализатор `--load school_mind.bin --viz`.

================================================================================
МОДУЛЬ 1: БАЗОВЫЕ АБСТРАКЦИИ И ОБЩИЕ АЛГОРИТМЫ
================================================================================

[Q]: Что такое переменная и память?
[C]: code_var -> lon -> teh_pamyat_ram -> awen -> ijo
[A]: Переменная — это именованная область в оперативной памяти, которая хранит значение. В Python тип определяется динамически, в Rust и C++ — статически при компиляции.

[Q]: Как работает условие if else?
[C]: la -> lon -> pali -> wan -> ante -> pali -> tu
[A]: Ветвление проверяет логическое условие: если истина, выполняется первая ветка, иначе — вторая.
[RUST]:
if x > 0 { println!("positive"); } else { println!("non-positive"); }
[PYTHON]:
if x > 0: print("positive")
else: print("non-positive")
[CPP]:
if (x > 0) { std::cout << "positive\n"; } else { std::cout << "non-positive\n"; }

[Q]: Как сделать цикл по списку или массиву?
[C]: sike -> tawa -> ale -> ijo -> insa -> kulupu
[A]: Цикл последовательно проходит по каждому элементу коллекции и применяет к нему операцию.
[RUST]:
for item in items.iter() { process(item); }
[PYTHON]:
for item in items: process(item)
[CPP]:
for (const auto& item : items) { process(item); }

[Q]: Что такое функция и зачем она нужна?
[C]: code_fn -> kama_jo -> ijo -> pali -> pana -> sona_sin
[A]: Функция инкапсулирует логику: принимает входные аргументы, преобразует их и возвращает результат.

================================================================================
МОДУЛЬ 2: RUST — ВЛАДЕНИЕ, ЗАИМСТВОВАНИЕ, БЕЗОПАСНОСТЬ И АСИНХРОННОСТЬ
================================================================================

[Q]: Как работает владение (Ownership) в Rust?
[C]: code_yazyk_rust -> wan -> jan_lawa -> awen -> teh_pamyat_ram -> weka
[A]: У каждого значения в Rust ровно один владелец. Когда владелец выходит из области видимости, память освобождается автоматически без сборщика мусора.
[RUST]:
let s1 = String::from("hello");
let s2 = s1; // владение перемещено в s2, s1 больше недействителен

[Q]: В чём разница между &T и &mut T в Rust?
[C]: code_borrow -> lukin -> mute -> anu -> ante -> wan
[A]: Можно иметь сколько угодно неизменяемых ссылок (&T) одновременно либо ровно одну изменяемую ссылку (&mut T). Это исключает гонки данных на этапе компиляции.
[RUST]:
fn read_val(v: &Vec<i32>) -> usize { v.len() }
fn push_val(v: &mut Vec<i32>, x: i32) { v.push(x); }

[Q]: Как обрабатывать ошибки в Rust без panic?
[C]: code_bag -> ala -> pakala -> kepeken -> Result -> Option
[A]: Используй перечисления Option<T> (есть значение или None) и Result<T, E> (успех Ok или ошибка Err) вместе с оператором ? для проброса ошибок.
[RUST]:
fn parse_id(s: &str) -> Result<u64, std::num::ParseIntError> {
    let id = s.trim().parse::<u64>()?;
    Ok(id)
}

[Q]: Как описать структуру и методы в Rust?
[C]: code_struct -> kulupu -> data -> en -> code_fn -> impl
[A]: Данные хранятся в struct, а поведение реализуется в блоке impl.
[RUST]:
struct Neuron { potential: f32, threshold: f32 }
impl Neuron {
    fn fire(&mut self) -> bool {
        if self.potential >= self.threshold { self.potential = 0.0; true } else { false }
    }
}

[Q]: Как сделать многопоточность и каналы в Rust?
[C]: pali_mute -> tenpo_sama -> linja -> pana -> sona
[A]: Потоки создаются через std::thread::spawn, а безопасный обмен сообщениями идёт через каналы mpsc или потокобезопасные обёртки Arc<Mutex<T>>.
[RUST]:
use std::sync::mpsc;
use std::thread;
let (tx, rx) = mpsc::channel();
thread::spawn(move || { tx.send(42).unwrap(); });
let val = rx.recv().unwrap();

[Q]: Как работает async await в Rust с Tokio?
[C]: tenpo -> awen -> ala -> pali -> linja -> wawa
[A]: Асинхронный код не блокирует поток при ожидании ввода-вывода: Future выполняется кооперативно планировщиком Tokio.
[RUST]:
async fn fetch_data(url: &str) -> Result<String, reqwest::Error> {
    let body = reqwest::get(url).await?.text().await?;
    Ok(body)
}

[Q]: Как работать с итераторами и замыканиями в Rust?
[C]: sike -> nasin -> pali -> kulupu -> pana -> sin
[A]: Итераторы в Rust ленивые и компилируются в машинный код без накладных расходов (zero-cost abstractions).
[RUST]:
let evens_sq: Vec<i32> = (1..=10).filter(|x| x % 2 == 0).map(|x| x * x).collect();

================================================================================
МОДУЛЬ 3: PYTHON — АСИНХРОННОСТЬ, ДЕКОРАТОРЫ, ТИПИЗАЦИЯ И ДАННЫЕ
================================================================================

[Q]: Как писать чистые генераторы списков и словарей в Python?
[C]: pali -> kulupu -> lili -> wawa -> nasin
[A]: List и dict comprehensions позволяют создавать и фильтровать коллекции в одну читаемую строку.
[PYTHON]:
squares = [x * x for x in range(10) if x % 2 == 0]
index_map = {name: i for i, name in enumerate(names)}

[Q]: Как работают декораторы в Python?
[C]: code_fn -> insa -> code_fn -> ante -> pali
[A]: Декоратор — это функция-обёртка, которая принимает другую функцию и расширяет её поведение без изменения исходного кода.
[PYTHON]:
import functools, time
def timer(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        res = fn(*args, **kwargs)
        print(f"{fn.__name__}: {time.perf_counter() - t0:.4f}s")
        return res
    return wrapper

[Q]: Как работает асинхронность asyncio в Python?
[C]: sike -> tenpo -> pali_mute -> linja -> awen
[A]: Цикл событий asyncio переключает корутины (async def) на точках await, позволяя обрабатывать тысячи сетевых соединений в одном потоке.
[PYTHON]:
import asyncio
async def worker(n: int) -> int:
    await asyncio.sleep(0.1)
    return n * 2
async def main():
    results = await asyncio.gather(*(worker(i) for i in range(5)))

[Q]: Как работать с файлами и контекстными менеджерами в Python?
[C]: open -> lipu -> pali -> close -> awen
[A]: Конструкция with гарантирует закрытие файла или освобождение ресурса даже при возникновении исключения.
[PYTHON]:
with open("data.json", "r", encoding="utf-8") as f:
    content = f.read()

[Q]: Как использовать dataclasses и типизацию в Python?
[C]: code_struct -> data -> nasin -> pona -> lukin
[A]: Аннотации типов и @dataclass делают структуры данных строгими, читаемыми и избавляют от шаблонного __init__.
[PYTHON]:
from dataclasses import dataclass
@dataclass(slots=True)
class Synapse:
    src: int
    dst: int
    weight: float = 0.5

[Q]: Как писать генераторы через yield в Python?
[C]: pana -> wan -> ijo -> tenpo -> sike -> awen
[A]: Функция с yield возвращает итератор и вычисляет элементы по мере запроса, не загружая весь объём данных в оперативную память.
[PYTHON]:
def fibonacci(limit: int):
    a, b = 0, 1
    while a < limit:
        yield a
        a, b = b, a + b

================================================================================
МОДУЛЬ 4: C++ (C++20) — RAII, УМНЫЕ УКАЗАТЕЛИ, ШАБЛОНЫ И СКОРОСТЬ
================================================================================

[Q]: Что такое RAII и умные указатели в современном C++?
[C]: awen -> teh_pamyat_ram -> sike -> life -> ala -> pakala
[A]: RAII привязывает владение ресурсом к времени жизни объекта. Вместо ручного new/delete используй std::unique_ptr и std::shared_ptr.
[CPP]:
#include <memory>
struct Node { int id; };
auto ptr = std::make_unique<Node>(Node{1}); // память освободится автоматически

[Q]: В чём разница между указателем и ссылкой в C++?
[C]: linja -> teh_pamyat_ram -> wan -> ante -> null
[A]: Ссылка (T&) обязана быть инициализирована при создании и не может быть пустой. Указатель (T*) хранит адрес памяти, может быть nullptr и переназначаться.
[CPP]:
void increment(int& ref) { ref += 1; }
void maybe_increment(int* ptr) { if (ptr) *ptr += 1; }

[Q]: Как работают шаблоны (Templates) и концепты (Concepts) в C++20?
[C]: nasin -> ale -> type -> pali -> wan -> code_fn
[A]: Шаблоны позволяют писать обобщённый код без накладных расходов в рантайме, а concepts ограничивают допустимые типы при компиляции.
[CPP]:
#include <concepts>
template<typename T> requires std::integral<T>
T add(T a, T b) { return a + b; }

[Q]: Как эффективно использовать std::vector и move-семантику в C++?
[C]: tawa -> data -> ala -> copy -> wawa -> speed
[A]: std::move передаёт владение внутренним буфером без глубокого копирования памяти, а reserve() заранее выделяет нужный объём.
[CPP]:
#include <vector>
#include <utility>
std::vector<int> a;
a.reserve(1000);
std::vector<int> b = std::move(a); // O(1) перемещение указателя

[Q]: Как устроена работа с многопоточностью в C++ (std::jthread, std::atomic)?
[C]: pali_mute -> wawa -> synchro -> ala -> race
[A]: std::atomic обеспечивает lock-free операции над счётчиками, а std::jthread автоматически вызывает join() в деструкторе.
[CPP]:
#include <atomic>
#include <thread>
std::atomic<int> counter{0};
{
    std::jthread t([&]{ counter.fetch_add(1, std::memory_order_relaxed); });
}

================================================================================
МОДУЛЬ 5: АЛГОРИТМЫ И СТРУКТУРЫ ДАННЫХ (RUST / PYTHON / C++)
================================================================================

[Q]: Напиши бинарный поиск (Binary Search)
[C]: alasa -> insa -> sort -> kulupu -> tu -> lili
[A]: Бинарный поиск делит отсортированный массив пополам на каждом шаге и находит элемент за O(log N).
[RUST]:
fn binary_search(arr: &[i32], target: i32) -> Option<usize> {
    let (mut l, mut r) = (0, arr.len());
    while l < r {
        let m = l + (r - l) / 2;
        if arr[m] == target { return Some(m); }
        if arr[m] < target { l = m + 1; } else { r = m; }
    }
    None
}
[PYTHON]:
def binary_search(arr: list[int], target: int) -> int:
    l, r = 0, len(arr) - 1
    while l <= r:
        m = (l + r) // 2
        if arr[m] == target: return m
        if arr[m] < target: l = m + 1
        else: r = m - 1
    return -1
[CPP]:
int binary_search(const std::vector<int>& arr, int target) {
    int l = 0, r = static_cast<int>(arr.size()) - 1;
    while (l <= r) {
        int m = l + (r - l) / 2;
        if (arr[m] == target) return m;
        if (arr[m] < target) l = m + 1; else r = m - 1;
    }
    return -1;
}

[Q]: Как найти два числа в массиве, дающих в сумме target (Two Sum)?
[C]: alasa -> tu -> nanpa -> pana -> sum -> kepeken -> map
[A]: Используй хэш-таблицу для хранения уже просмотренных чисел и их индексов — решение за линейное время O(N).
[RUST]:
use std::collections::HashMap;
fn two_sum(nums: &[i32], target: i32) -> Option<(usize, usize)> {
    let mut seen = HashMap::new();
    for (i, &x) in nums.iter().enumerate() {
        if let Some(&j) = seen.get(&(target - x)) { return Some((j, i)); }
        seen.insert(x, i);
    }
    None
}
[PYTHON]:
def two_sum(nums: list[int], target: int) -> tuple[int, int] | None:
    seen = {}
    for i, x in enumerate(nums):
        if (need := target - x) in seen: return (seen[need], i)
        seen[x] = i
    return None
[CPP]:
#include <unordered_map>
#include <optional>
std::optional<std::pair<int,int>> two_sum(const std::vector<int>& nums, int target) {
    std::unordered_map<int, int> seen;
    for (int i = 0; i < (int)nums.size(); ++i) {
        if (auto it = seen.find(target - nums[i]); it != seen.end()) return {{it->second, i}};
        seen[nums[i]] = i;
    }
    return std::nullopt;
}

[Q]: Как сделать обход графа в ширину (BFS)?
[C]: tawa -> sike -> linja -> kulupu -> alasa -> nasin
[A]: BFS использует очередь (FIFO) для послойного обхода вершин и находит кратчайший путь в невзвешенном графе за O(V + E).
[RUST]:
use std::collections::{VecDeque, HashSet};
fn bfs(start: usize, adj: &[Vec<usize>]) -> Vec<usize> {
    let mut visited = HashSet::from([start]);
    let mut q = VecDeque::from([start]);
    let mut order = Vec::new();
    while let Some(u) = q.pop_front() {
        order.push(u);
        for &v in &adj[u] {
            if visited.insert(v) { q.push_back(v); }
        }
    }
    order
}
[PYTHON]:
from collections import deque
def bfs(start: int, adj: list[list[int]]) -> list[int]:
    visited = {start}
    q = deque([start])
    order = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in adj[u]:
            if v not in visited:
                visited.add(v)
                q.append(v)
    return order
[CPP]:
#include <queue>
#include <vector>
std::vector<int> bfs(int start, const std::vector<std::vector<int>>& adj) {
    std::vector<bool> vis(adj.size(), false);
    std::queue<int> q;
    std::vector<int> order;
    vis[start] = true; q.push(start);
    while (!q.empty()) {
        int u = q.front(); q.pop();
        order.push_back(u);
        for (int v : adj[u]) {
            if (!vis[v]) { vis[v] = true; q.push(v); }
        }
    }
    return order;
}
