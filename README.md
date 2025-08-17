# Обнаружение фейковых новостей — ВКР по ДПО "**Искусственный интеллект и машинное обучение**"

Этот репозиторий — оформленная реализация проекта `./notebooks/playground.ipynb`.
Также в репозитории представлена презентация к проекту `./preview.pdf`.


## Технологический стек
Python, PyTorch, Gensim, HuggingFace Transformers, scikit-learn, NLTK, Matplotlib, WordCloud. 

## Данные
Используется бинарный датасет **ISOT Fake News Detection**: ~44898 текстов. 


## Подготовка данных (бейзлайны)
Для простых моделей использовалась тривиальная токенизация на уровне слов (идея WordPunctTokenizer / BoW / TF‑IDF).

## Модели и эксперименты

### Бейзлайны
- **Generative (Наивный Байес, BoW)** — *score ≈ 0.978*.  
- **Discriminative (Логистическая регрессия, BoW)** — *score ≈ 0.994*.   
- **Discriminative (Логистическая регрессия, TF‑IDF)** — *score ≈ 0.994*. 
- **Discriminative (Логистическая регрессия, FastText‑эмбеддинги)** — *score ≈ 0.998*. 

Скрипт запуска бейзлайнов: `python -m scripts.run_baselines --fake_csv /path/Fake.csv --true_csv /path/True.csv`

### Собственная архитектура генеративной модели 
Гиперпараметры примера: `batch_size=16`, `epochs=5`, `optimizer=Adam`, `avg_loss≈5e-5`; *score ≈ 1.00*.  

### Трансформеры
**BERT** — предобучение на задачах NSP и MLM (BookCorpus + English Wikipedia, ~16GB), словарь 30522 токенов, `max_seq_len=512`.  

**RoBERTa** — предобучение только на MLM (NSP убран), объём данных ~160GB, словарь 50265 токенов, `max_seq_len=512`; токенизация BPE вместо WordPiece. Пример fine‑tune в презентации: `batch_size=16`, `weight_decay=0.01`, `learning_rate=0.01`, `max_seq_len=512`. 

**Отчётные результаты из презентации:** BERT ~ **1.00** accuracy; RoBERTa ~ **0.998** accuracy. 



## Установка
Рекомендуется виртуальная среда:
```
pip install -r requirements.txt
```

## Запуск обучения трансформеров
Базовый пример (RoBERTa с дефолтными значениями LR):
```
python -m scripts.train_hf --fake_csv /path/Fake.csv --true_csv /path/True.csv   --model_name roberta-base --output_dir ./outputs/roberta --epochs 2 --batch 16 --lr 3e-5
```


## Запуск бейзлайнов
```
python -m scripts.run_baselines --fake_csv /path/Fake.csv --true_csv /path/True.csv
```

## Оценка модели
```
python -m scripts.evaluate --fake_csv /path/Fake.csv --true_csv /path/True.csv   --model_dir ./outputs/roberta
```

## Аналитика и визуализация
В `analyzer.py` предусмотрены:
- облака слов для классов/корпуса;
- матрица ошибок;
- ROC‑кривая и AUC.
Файлы сохраняются в указанную папку.

