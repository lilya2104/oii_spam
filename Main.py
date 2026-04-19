from kursach_oii.DataPreparation import read_csv, prepare_index, div_train_test, prepare_text
from kursach_oii.NaiveBayesClassifier import NaiveBayesClassifier
from kursach_oii.NaiveBayesLearner import NaiveBayesLearner
from kursach_oii.NaiveBayesModel import NaiveBayesModel

url = 'https://raw.githubusercontent.com/lilya2104/practic/refs/heads/main/spam.csv'
df = read_csv(url)
print('____________________________DataSet___________________________')
print(df.head(5))


counts = df['Category'].value_counts()
print("\nРаспределение сообщений:")
print(f"Spam: {counts.get('spam')} документов, что составляет {round(counts.get('spam')*100/5574, 1)}% датасета")
print(f"Ham: {counts.get('ham')} документов, что составляет {round(counts.get('ham')*100/5574, 1)}% датасета")

print("\n_______________Датасет до кодирования классов________________")
print(df.head(5))
prepare_index(df)
print("\n______________Датасет после кодирования классов_______________")
print(df.head(5))

x_train, y_train, x_test, y_test = div_train_test(df)

print("\nОбучающая выборка:")
for x in x_train[51:56]:
    print("\t", x)
print(y_train[51:56])
print("\nТестовая выборка:")
for x in x_test[38:43]:
    print("\t", x)
print(y_test[38:43])

print()
primer = x_train[53]
print("Сообщение до обработки:")
print(primer)
words = prepare_text(primer)
print("Что получает алгоритм:")
for word in words:
    print(word, end=' ')
print()


model = NaiveBayesModel()
learner = NaiveBayesLearner()
print(f'\nСоздание модели... Модель создана: {model}')
model = learner.train(zip(x_train, y_train))
model.info()

classify = NaiveBayesClassifier(model)
accuracy = classify.check_with_testdf(zip(x_test, y_test))


print('\n\n__________________________Prediction__________________________')

test_text = [
    "Hey, are we still meeting for lunch tomorrow at 1 PM? Let me know if the time works for you.",
    "Don't forget to pick up milk on your way home. Love you!",
    "Congratulations! You've won a $1000 Amazon gift card. Click here to claim your prize now.",
    "URGENT: Your bank account has been suspended. Verify your identity immediately to avoid permanent closure."
]
for text in test_text:
    result = classify.classify(text)
    print(f"'{text}' -> {'spam' if result == 1 else 'ham'}")


print('\n\n________________________Top Spam Words________________________')
model.top_spam_words(1, 10)
print('\n\n________________________Top Ham Words_________________________')
model.top_spam_words(0, 10)

print('\n\n__________________________Vocabulary__________________________')
model.view_vocabulary(15)