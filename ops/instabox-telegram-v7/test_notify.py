import csv
from datetime import datetime, time, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import notify


class NotificationTests(unittest.TestCase):
    start = datetime(2026, 12, 10, 8)
    top = notify.ANIMALS[:10]
    forecast = notify.ANIMALS[10:20]
    hours = [time(hour) for hour in range(8, 20)]

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.state = self.root / "state" / "state.json"

    def write_csv(self, path, fields, rows, encoding="utf-8-sig"):
        with path.open("w", newline="", encoding=encoding) as handle:
            writer = csv.writer(handle)
            writer.writerow(fields)
            writer.writerows(rows)

    def release(self, name, marks, forecast_offset=0):
        release = self.root / name
        out = release / "v7_output"
        out.mkdir(parents=True)
        turns, actual = [], []
        turn = self.start
        # Un turno anterior de cada hora fija el horario aun si después faltan datos.
        schedule = [turn - timedelta(days=1) + timedelta(hours=h) for h in range(12)]
        active = []
        for mark in marks:
            active.append(turn)
            turn = notify.following_turn(turn, self.hours)
        for dt, mark in zip(schedule + active, "H" * len(schedule) + marks):
            if mark == "-":
                continue
            winner = self.top[0] if mark == "H" else "mono"
            animals = [winner] if mark == "P" else [winner, "cebra"]
            turns.append([dt.isoformat(sep=" "), ",".join(self.top), ",".join(animals), mark == "H"])
            for lot, animal in zip(notify.LOTTERIES, animals):
                actual.append([dt.date().isoformat(), lot, "%02d" % notify.NUMBERS[animal], animal,
                               dt.strftime("%I:%M %p" if lot == "lagranjita" else "%H:%M")])
            actual.append([dt.date().isoformat(), "lottoactivoint", "0", "delfin", dt.strftime("%H:%M")])
        self.write_csv(release / "resultados.csv", ["date", "lottery", "number", "animal", "time"], actual, "utf-8")
        self.write_csv(out / "backtest.csv", ["datetime", "top10", "real_animals", "hit"], turns)
        forecast_time = turn + timedelta(hours=forecast_offset)
        self.write_csv(out / "prob-animal-next-turn.csv", ["datetime", "animal", "rank"],
                       [(forecast_time, animal, rank) for rank, animal in enumerate(self.forecast, 1)])
        return release, active[-1] + timedelta(minutes=15)

    def test_alerts_from_fourth_and_not_twice(self):
        sender = Mock()
        for name, marks, count in [("three", "HMMM", 0), ("four", "HMMMM", 1),
                                   ("republished", "HMMMM", 1), ("five", "HMMMMM", 2),
                                   ("hit", "HMMMMMH", 2)]:
            with self.subTest(name=name):
                release, now = self.release(name, marks)
                notify.evaluate(release, self.state, now, sender)
                notify.evaluate(release, self.state, now, sender)
                self.assertEqual(sender.call_count, count)
        fourth, fifth = [call.args[0] for call in sender.call_args_list]
        self.assertIn("4 fallos consecutivos", fourth)
        self.assertIn("5 fallos consecutivos", fifth)
        self.assertIn("La Granjita: 13 Mono", fourth)
        self.assertIn("Lotto Activo: 23 Cebra", fourth)
        self.assertNotIn("Internacional", fourth)
        self.assertIn("Top 10 que falló: 00 Delfin, 01 Carnero", fourth)
        self.assertIn("1. 10 Tigre", fourth)
        self.assertIn("10. 19 Chivo", fourth)
        self.assertIn(notify.DASHBOARD, fourth)

    def test_partial_results_and_missing_turn_break_the_streak(self):
        for name, marks, streak in [("partial", "MMMMMP", 0), ("partial-between", "MMPMMM", 3),
                                    ("missing", "MM-MMM", 3)]:
            with self.subTest(name=name):
                release, _ = self.release(name, marks)
                self.assertEqual(notify.read_snapshot(release).streak, streak)

    def test_overnight_is_consecutive(self):
        release, _ = self.release("late", "H" * 8 + "MMMM")
        snapshot = notify.read_snapshot(release)
        self.assertEqual(snapshot.streak, 4)
        self.assertEqual(snapshot.turn, datetime(2026, 12, 10, 19))
        self.assertEqual(snapshot.next_turn, datetime(2026, 12, 11, 8))
        release, _ = self.release("next-morning", "H" * 8 + "MMMMM")
        self.assertEqual(notify.read_snapshot(release).streak, 5)

    def test_expired_forecast_not_sent(self):
        release, _ = self.release("late", "MMMM")
        sender = Mock()
        notify.evaluate(release, self.state, datetime(2026, 12, 10, 12), sender)
        sender.assert_not_called()

    def test_forecast_for_another_turn_not_sent(self):
        release, now = self.release("misaligned", "MMMM", forecast_offset=1)
        sender = Mock()
        with self.assertRaisesRegex(ValueError, "próximo turno"):
            notify.evaluate(release, self.state, now, sender)
        sender.assert_not_called()

    def test_known_rejection_retries_but_uncertain_delivery_does_not(self):
        release, now = self.release("four", "MMMM")
        sender = Mock(side_effect=notify.TelegramRejected("HTTP 429"))
        with self.assertRaises(notify.TelegramRejected):
            notify.evaluate(release, self.state, now, sender)
        sender.side_effect = notify.TelegramError("unknown")
        with self.assertRaises(notify.TelegramError):
            notify.evaluate(release, self.state, now, sender)
        sender.side_effect = None
        notify.evaluate(release, self.state, now, sender)
        self.assertEqual(sender.call_count, 2)

    def test_configure_accepts_only_exact_code_in_private_chat(self):
        config = self.root / "config" / "telegram.json"
        updates = [
            {"message": {"chat": {"type": "group", "id": -3}, "text": "V7-example"}},
            {"message": {"chat": {"type": "private", "id": 25}, "text": "/start"}},
            {"message": {"chat": {"type": "private", "id": 42}, "text": "V7-example"}},
        ]
        with (patch.object(notify, "CONFIG", config), patch("sys.stdin.isatty", return_value=True),
              patch("getpass.getpass", return_value="123:fake"), patch("builtins.input"),
              patch("secrets.token_hex", return_value="example"),
              patch("notify.telegram", side_effect=[{"username": "example_bot"}, updates, {}]) as api):
            notify.configure()
        self.assertEqual(api.call_args.kwargs["chat_id"], 42)
        self.assertEqual(config.stat().st_mode & 0o777, 0o600)
        self.assertEqual(notify.read_json(config)["chat_id"], 42)


if __name__ == "__main__":
    unittest.main()
