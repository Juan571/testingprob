"""Alerta del Top 10 consolidado de V7 a partir de una publicación de Instabox."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta
import fcntl
import getpass
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import secrets
import sys
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo


CARACAS = ZoneInfo("America/Caracas")
CURRENT = Path("/data/workspace/testingprob/current")
CONFIG = Path.home() / ".config/testingprob-telegram-v7/telegram.json"
STATE_DIR = Path(os.environ.get("STATE_DIRECTORY", Path.home() / ".local/state/testingprob-telegram-v7"))
DASHBOARD = "https://8000-agrgnsnpopa2zax244ltyvivhi.instabox.tech/"
LOTTERIES = {"lagranjita": "La Granjita", "lottoactivo": "Lotto Activo"}
ANIMALS = (
    "delfin carnero toro ciempies alacran leon rana perico raton aguila "
    "tigre gato caballo mono paloma zorro oso pavo burro chivo cochino "
    "gallo camello cebra iguana gallina vaca perro zamuro elefante caiman "
    "lapa ardilla pescado venado jirafa culebra ballena"
).split()
NUMBERS = {name: index for index, name in enumerate(ANIMALS)}


def animal_label(animal):
    return f"{NUMBERS[animal]:02d} {animal.capitalize()}"


@dataclass(frozen=True)
class CompletedTurn:
    when: datetime
    winners: dict[str, str]
    top: tuple[str, ...]
    hit: bool


@dataclass(frozen=True)
class Snapshot:
    turn: datetime
    streak: int
    winners: dict[str, str]
    previous: tuple[str, ...]
    next_turn: datetime
    forecast: tuple[str, ...]

    def message(self):
        real = "\n".join(f"• {name}: {animal_label(self.winners[key])}" for key, name in LOTTERIES.items())
        previous = ", ".join(map(animal_label, self.previous))
        forecast = "\n".join(f"{rank}. {animal_label(animal)}" for rank, animal in enumerate(self.forecast, 1))
        return (
            f"⚠️ V7 · {self.streak} fallos consecutivos en el Top 10\n\n"
            f"Último turno: {self.turn:%d/%m/%Y %H:%M} (Caracas)\n"
            f"Ganadores:\n{real}\nTop 10 que falló: {previous}\n\n"
            f"Próximo turno: {self.next_turn:%d/%m/%Y %H:%M} (Caracas)\n"
            f"Top 10 predicho por V7:\n{forecast}\n\n"
            f"Dashboard V7: {DASHBOARD}\nLa racha no garantiza un acierto."
        )


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def following_turn(turn, hours):
    for hour in hours:
        if hour > turn.time():
            return datetime.combine(turn.date(), hour)
    return datetime.combine(turn.date() + timedelta(days=1), hours[0])


def draw_time(row):
    date = row["date"].strip()
    hour = row["time"].strip()
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %I:%M %p"):
        try:
            return datetime.strptime(f"{date} {hour}", fmt)
        except ValueError:
            continue
    return None


def valid_top(animals):
    return len(animals) == 10 and len(set(animals)) == 10 and all(a in NUMBERS for a in animals)


def read_turns(release):
    turns = {datetime.fromisoformat(row["datetime"]): row
             for row in csv_rows(release / "v7_output" / "backtest.csv")}
    if not turns:
        raise ValueError("El backtest de V7 está vacío.")
    ordered = sorted(turns)
    earliest = ordered[0].date().isoformat()
    results = defaultdict(lambda: defaultdict(set))
    for row in csv_rows(release / "resultados.csv"):
        lottery = row["lottery"].strip()
        if lottery not in LOTTERIES or row["date"].strip() < earliest:
            continue
        turn = draw_time(row)
        if turn in turns:
            animal = row["animal"].strip().lower()
            results[turn][lottery].add("cebra" if animal == "zebra" else animal)

    complete = {}
    for turn in ordered:
        draws = results.get(turn, {})
        if draws.keys() != LOTTERIES.keys() or any(len(names) != 1 for names in draws.values()):
            continue  # Esperar a las dos loterías y no contar datos en conflicto.
        actual = {lottery: next(iter(names)) for lottery, names in draws.items()}
        row = turns[turn]
        top = tuple(row["top10"].split(","))
        hit = bool(set(actual.values()).intersection(top))
        if (not valid_top(top) or any(animal not in NUMBERS for animal in actual.values())
                or set(actual.values()) != set(row["real_animals"].split(","))
                or row["hit"].strip().lower() != str(hit).lower()):
            continue
        complete[turn] = CompletedTurn(turn, actual, top, hit)
    return ordered, complete


def read_snapshot(release):
    output = release / "v7_output"
    ordered, complete = read_turns(release)
    latest = ordered[-1]
    hours = sorted({turn.time() for turn in ordered})
    streak = 0
    later = None
    for turn in reversed(ordered):
        if later is not None and following_turn(turn, hours) != later:
            break  # No unir tramos separados por un turno sin resultado.
        row = complete.get(turn)
        if row is None or row.hit:
            break
        streak += 1
        later = turn
    previous = complete.get(latest)

    forecast_rows = sorted(csv_rows(output / "prob-animal-next-turn.csv"), key=lambda row: int(row["rank"]))[:10]
    next_turn = following_turn(latest, hours)
    forecast = tuple(row["animal"] for row in forecast_rows)
    if (not valid_top(forecast) or [int(row["rank"]) for row in forecast_rows] != list(range(1, 11))
            or any(datetime.fromisoformat(row["datetime"]) != next_turn for row in forecast_rows)):
        raise ValueError("El Top 10 no corresponde al próximo turno esperado de V7.")
    return Snapshot(latest, streak, previous.winners if previous else {},
                    previous.top if previous else (), next_turn, forecast)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(data, handle)
            handle.flush()
            os.fsync(handle.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


class TelegramError(RuntimeError):
    """Entrega incierta: no volver a enviar automáticamente ese turno."""


class TelegramRejected(TelegramError):
    """Telegram confirmó que no aceptó la solicitud; permite reintentar."""


def telegram(token, method, *, request_timeout=12, **payload):
    if not re.fullmatch(r"\d+:[A-Za-z0-9_-]+", token):
        raise ValueError("Formato de token inválido.")
    request = Request(
        f"https://api.telegram.org/bot{token}/{method}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=request_timeout) as response:
            result = json.load(response)
    except HTTPError as exc:
        error = TelegramRejected if 400 <= exc.code < 500 else TelegramError
        raise error(f"Telegram devolvió HTTP {exc.code}.") from None
    except (URLError, OSError, ValueError, HTTPException):
        raise TelegramError("No se pudo confirmar la respuesta de Telegram.") from None
    if not isinstance(result, dict) or result.get("ok") is not True or "result" not in result:
        raise TelegramError("Respuesta inesperada de Telegram.")
    return result["result"]


def configure():
    if not sys.stdin.isatty():
        raise ValueError("Abre una sesión SSH interactiva para configurar el bot.")
    token = getpass.getpass("Token de BotFather (no se mostrará): ").strip()
    bot = telegram(token, "getMe")
    code = f"V7-{secrets.token_hex(8)}"
    print(f"En Telegram, abre @{bot['username']}, pulsa Iniciar y envíale este código: {code}")
    input("Cuando lo hayas enviado, pulsa Enter aquí. ")
    updates = telegram(token, "getUpdates", allowed_updates=["message"])
    for update in updates:
        message = update.get("message", {})
        chat = message.get("chat", {})
        if chat.get("type") == "private" and message.get("text") == code:
            telegram(token, "sendMessage", chat_id=chat["id"], text="✅ Chat privado vinculado a las alertas de V7.")
            CONFIG.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            CONFIG.parent.chmod(0o700)
            write_json(CONFIG, {"token": token, "chat_id": chat["id"]})
            print("Vinculación guardada. Puedes activar el timer.")
            return
    raise ValueError("No encontré el código en el chat privado del bot. Ejecuta configure otra vez.")


def evaluate(release, state_file, now, send):
    state = read_json(state_file) if state_file.exists() else {}
    if state.get("checked_release") == str(release):
        return
    snapshot = read_snapshot(release)
    if now < snapshot.turn:
        return
    key = snapshot.turn.isoformat()
    if (snapshot.streak >= 4 and now < snapshot.next_turn
            and key > state.get("attempted_through", "")):
        # Reservar el turno antes del envío: Telegram no ofrece una clave de idempotencia.
        write_json(state_file, {**state, "attempted_through": key})
        try:
            send(snapshot.message())
        except TelegramRejected:
            write_json(state_file, state)
            raise
        state["attempted_through"] = key
        print(f"Alerta V7 enviada para {key} (racha de {snapshot.streak}).")
    write_json(state_file, {**state, "checked_release": str(release)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("configure", "run", "preview"))
    parser.add_argument("--current", type=Path, default=CURRENT)
    args = parser.parse_args()
    try:
        if args.action == "configure":
            configure()
            return 0
        release = args.current.resolve(strict=True)
        if args.action == "preview":
            snapshot = read_snapshot(release)
            print(f"Último turno: {snapshot.turn:%Y-%m-%d %H:%M}; racha: {snapshot.streak}; "
                  f"próximo turno: {snapshot.next_turn:%Y-%m-%d %H:%M} (Caracas).")
            if snapshot.streak >= 4:
                print(snapshot.message())
            return 0
        config = read_json(CONFIG)
        STATE_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (STATE_DIR / "run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            now = datetime.now(CARACAS).replace(tzinfo=None)
            evaluate(release, STATE_DIR / "state.json", now, lambda text: telegram(
                config["token"], "sendMessage", chat_id=config["chat_id"], text=text,
                link_preview_options={"is_disabled": True},
            ))
    except TelegramRejected as exc:
        print(f"V7 Telegram: {exc} Se podrá reintentar mientras el siguiente turno esté pendiente.", file=sys.stderr)
        return 1
    except TelegramError as exc:
        print(f"V7 Telegram: {exc} No se reenvía el mismo turno si el envío fue incierto.", file=sys.stderr)
        return 1
    except (OSError, KeyError, ValueError) as exc:
        print(f"V7 Telegram: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
