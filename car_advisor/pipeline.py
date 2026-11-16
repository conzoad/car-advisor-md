"""Полный пайплайн одной командой: загрузка данных → БД → качество данных → обучение моделей.

Запуск: python -m car_advisor.pipeline [--quick] [--no-tune] [--fresh]
"""

from __future__ import annotations

import argparse

from car_advisor import config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="быстрое обучение (3 фолда, без тюнинга)")
    parser.add_argument("--no-tune", action="store_true", help="без подбора гиперпараметров")
    parser.add_argument("--fresh", action="store_true", help="пересоздать SQLite-базу с нуля")
    args = parser.parse_args()

    from car_advisor.data import database, quality
    from car_advisor.data.download import download_dataset
    from car_advisor.ml import train

    if args.fresh and config.DATABASE_URL.startswith("sqlite"):
        for suffix in ("", "-wal", "-shm"):
            (config.DATA_DIR / f"cars.db{suffix}").unlink(missing_ok=True)

    print("1/4 Загрузка открытого датасета (Kaggle, CC0)")
    raw = download_dataset()
    print(f"    {len(raw):,} объявлений")
    print("2/4 Загрузка в базу данных")
    engine = database.init_db()
    database.load_raw_listings(raw, engine)
    print("3/4 Проверка качества и очистка")
    quality.main()
    print("4/4 Обучение и сравнение моделей")
    train.main(tune=not args.no_tune, quick=args.quick)


if __name__ == "__main__":
    main()
