"""Единый формат промпта и парсеры ответа.

Один источник истины для экспорта данных, офлайн-оценки и API: текст инструкции и
нумерация пассажей совпадают, иначе модель на инференсе видит другое распределение.
"""
RERANK_INSTRUCTION = (
    "Rank the passages by how well they answer the query. "
    "Output the passage numbers in ranking order (most relevant first) "
    "as a comma-separated list on one line, nothing else."
)


def build_rerank_prompt(query: str, passages: list[tuple[str, str]]) -> str:
    """Промпт passage rerank: запрос + пронумерованные пассажи (1..K)."""
    lines = "\n".join(f"{i}: {text}" for i, (_, text) in enumerate(passages, start=1))
    return f"{RERANK_INSTRUCTION}\n\nQuery: {query}\n\nPassages:\n{lines}"


def parse_permutation(out: str, k: int) -> list[int] | None:
    """Разбирает ответ модели в перестановку 1..k. `None`, если перестановка неполная/битая."""
    if not out:
        return None
    cleaned = out.replace("\n", ",").replace(";", ",").strip().strip(".")
    try:
        idxs = [int(x) for x in (t.strip() for t in cleaned.split(",")) if x]
    except ValueError:
        return None
    if sorted(idxs) != list(range(1, k + 1)):
        return None
    return idxs


def parse_partial(out: str, k: int) -> tuple[list[int], int]:
    """Разбирает ответ с допуском: возвращает (перестановка 1..k, сколько позиций взято из ответа).

    Правило (зафиксировано, без подгонки):
      1) читаем целые числа в порядке появления, мусорные токены пропускаем;
      2) первое вхождение индекса в 1..k сохраняем, повторы отбрасываем;
      3) недостающие индексы дописываем по возрастанию (= порядок ретривера);
      4) если не распознано ни одного индекса — возвращаем ([], 0), ответ невалиден.
    """
    seen: set[int] = set()
    order: list[int] = []
    cleaned = out.replace("\n", ",").replace(";", ",")
    for token in cleaned.split(","):
        token = token.strip().strip(".")
        if not token:
            continue
        try:
            value = int(token)
        except ValueError:
            continue
        if 1 <= value <= k and value not in seen:
            seen.add(value)
            order.append(value)
    kept = len(order)
    if kept == 0:
        return [], 0
    order.extend(i for i in range(1, k + 1) if i not in seen)
    return order, kept
