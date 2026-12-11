"""Atiende el comando privado /ultimos en el bot de V7."""

import argparse
from datetime import datetime
from functools import partial
import os
from pathlib import Path
import re
import sys

from notify import (
    CARACAS, CONFIG, CURRENT, LOTTERIES, TelegramError, animal_label, read_json,
    read_turns, telegram, write_json,
)


STATE_DIR = Path(os.environ.get("STATE_DIRECTORY", Path.home() / ".local/state/testingprob-telegram-v7-commands"))
COMMAND = {"command": "ultimos", "description": "Ver los tres últimos turnos completos de V7"}


def recent_message(current, now):
    ordered, complete = read_turns(current.resolve(strict=True))
    latest = [complete[turn] for turn in reversed(ordered) if turn <= now and turn in complete][:3]
    if not latest:
        return "No hay turnos completos disponibles en la última publicación de V7."
    blocks = [f"V7 · últimos turnos completos ({len(latest)}) · hora de Caracas"]
    for turn in latest:
        status = "✅ Acierto del Top 10" if turn.hit else "❌ Fallo del Top 10"
        winners = "\n".join(
            f"• {name}: {animal_label(turn.winners[key])}" for key, name in LOTTERIES.items()
        )
        blocks.append(f"{turn.when:%d/%m/%Y %H:%M} · {status}\n{winners}")
    return "\n\n".join(blocks)


def allowed_command(update, chat_id):
    message = update.get("message", {})
    chat = message.get("chat", {})
    if chat.get("type") != "private" or chat.get("id") != chat_id:
        return False
    if message.get("from", {}).get("id") != chat_id:
        return False
    words = (message.get("text") or "").split(maxsplit=1)
    return bool(words and re.fullmatch(r"/ultimos(?:@[A-Za-z0-9_]+)?", words[0]))


def poll_batch(api, chat_id, current, state_file, offset):
    # La siguiente consulta con offset confirma las actualizaciones atendidas.
    # Volver a consultar sin offset cuando la cola se vacíe evita conservar un ID
    # antiguo indefinidamente: Telegram puede reiniciar la secuencia tras una semana.
    params = {"timeout": 30 if offset is None else 0, "limit": 20, "allowed_updates": ["message"]}
    if offset is not None:
        params["offset"] = offset
    updates = api("getUpdates", request_timeout=42, **params)
    if not isinstance(updates, list):
        raise TelegramError("Respuesta inválida al consultar comandos.")
    if not updates:
        if offset is not None:
            write_json(state_file, {})
        return None

    reply = None
    for update in updates:
        update_id = int(update["update_id"])
        if offset is not None and update_id < offset:
            continue
        authorized = allowed_command(update, chat_id)
        if authorized and reply is None:
            try:
                reply = recent_message(current, datetime.now(CARACAS).replace(tzinfo=None))
            except (OSError, KeyError, ValueError):
                reply = "No pude leer la última publicación de V7. Intenta de nuevo en unos minutos."
                print("No se pudo leer V7 para /ultimos.", file=sys.stderr, flush=True)
        # No repetir una respuesta si se interrumpe el proceso durante el envío.
        offset = update_id + 1
        write_json(state_file, {"offset": offset})
        if authorized:
            try:
                api("sendMessage", chat_id=chat_id, text=reply)
                print("Respuesta /ultimos enviada.", flush=True)
            except TelegramError as exc:
                print(f"No se pudo confirmar la respuesta /ultimos: {exc}", file=sys.stderr, flush=True)
    return offset


def register_command(api, chat_id):
    scope = {"type": "chat", "chat_id": chat_id}
    existing = api("getMyCommands", scope=scope)
    commands = [item for item in existing if item.get("command") != COMMAND["command"]]
    api("setMyCommands", scope=scope, commands=[*commands, COMMAND])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "preview", "register"))
    parser.add_argument("--current", type=Path, default=CURRENT)
    args = parser.parse_args()
    try:
        if args.action == "preview":
            print(recent_message(args.current, datetime.now(CARACAS).replace(tzinfo=None)))
            return 0
        config = read_json(CONFIG)
        chat_id = config["chat_id"]
        if type(chat_id) is not int or chat_id <= 0:
            raise ValueError("El destino guardado no es un chat privado válido.")
        api = partial(telegram, config["token"])
        if args.action == "register":
            register_command(api, chat_id)
            print("Comando /ultimos registrado para el chat privado.")
            return 0
        state_file = STATE_DIR / "offset.json"
        offset = read_json(state_file).get("offset") if state_file.exists() else None
        print("Escucha privada de /ultimos iniciada.", flush=True)
        while True:
            offset = poll_batch(api, chat_id, args.current, state_file, offset)
    except (OSError, KeyError, ValueError, TelegramError) as exc:
        print(f"Comandos V7: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
