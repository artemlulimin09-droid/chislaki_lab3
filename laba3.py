import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
from sklearn.datasets import load_iris

np.random.seed(67)

a = np.random.normal(0, 1, 1000)
b = np.random.uniform(-3, 3, 1000)
c1 = np.random.normal(-2, 0.5, 500)
c2 = np.random.normal(2, 0.5, 500)
c = np.concatenate([c1, c2])
np.random.shuffle(c)

mas = [a, b, c]
names = ['a', 'b', 'c']
color = ['blue', 'orange', 'green']
pd.DataFrame({'a': a, 'b': b, 'c': c}).to_csv('chisla.csv', index=False)

iris = load_iris(as_frame=True)
d = iris.data
cols = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
d.columns = cols
vid = list(iris.target_names)

v = []
for i in iris.target:
    v.append(vid[i])
d['species'] = v
d.to_csv('iris.csv', index=False)

print('данные')
print('строка - один цветок')
print('sepal_length - длина чашелистика, см')
print('sepal_width - ширина чашелистика, см')
print('petal_length - длина лепестка, см')
print('petal_width - ширина лепестка, см')
print('species - вид')
print()
print('первые строки')
print(d.head())
print()
print('размер:', d.shape)
print('типы')
print(d.dtypes)
print()
print('пропуски')
print(d.isna().sum())

kol = []
for name in vid:
    x = d[d['species'] == name]
    kol.append(len(x))

t = pd.DataFrame({'species': vid, 'count': kol})
t['share'] = t['count'] / len(d)
print()
print('сколько цветов')
print(t)
t.to_csv('vidy.csv', index=False)

data = mas.copy()
for col in cols:
    data.append(d[col].tolist())

all_names = names + cols
head = ['count', 'min', 'max', 'mean', 'median', 'std', 'q25', 'q75', 'range', 'iqr']
tab = pd.DataFrame(columns=head)

for i in range(len(data)):
    x = data[i]
    q1 = np.quantile(x, 0.25)
    q3 = np.quantile(x, 0.75)
    tab.loc[all_names[i]] = [len(x), min(x), max(x), np.mean(x), np.median(x), np.std(x, ddof=1), q1, q3, max(x) - min(x), q3 - q1]
print()
print('таблица 1')
print('a, b, c - условные единицы, iris - см')
print('std - отклонение, q25 и q75 - квартили')
print('range - размах, iqr - разница квартилей')
print('отклонение считаем с делением на n - 1')
print(tab.round(4).to_string())
tab.loc[names].to_csv('tab1.csv')
tab.loc[cols].to_csv('tab2.csv')

gr = []
tab2 = pd.DataFrame(columns=head)
for name in vid:
    x = d[d['species'] == name]['petal_length'].tolist()
    gr.append(x)
    q1 = np.quantile(x, 0.25)
    q3 = np.quantile(x, 0.75)
    tab2.loc[name] = [len(x), min(x), max(x), np.mean(x), np.median(x), np.std(x, ddof=1), q1, q3, max(x) - min(x), q3 - q1]
print()
print('длина лепестка по видам, см')
print(tab2.round(4).to_string())
tab2.to_csv('tab3.csv')

x = sorted(a)
print()
print('начало a:', x[:5])
print('конец a:', x[-5:])
pd.DataFrame({'a': x}).to_csv('a_sort.csv', index=False)

name1 = names[0]
for name in names:
    if tab.loc[name, 'std'] > tab.loc[name1, 'std']:
        name1 = name
name2 = cols[0]
for name in cols:
    if tab.loc[name, 'iqr'] > tab.loc[name2, 'iqr']:
        name2 = name
print('больше std у:', name1)
print('больше iqr у:', name2)

lo = min(min(a), min(b), min(c))
hi = max(max(a), max(b), max(c))
bins = np.linspace(lo, hi, 21)

f, ax = plt.subplots(1, 3, figsize=(15, 5))
for i in range(3):
    ax[i].hist(mas[i], bins=bins, color=color[i], edgecolor='black')
    ax[i].axvline(np.mean(mas[i]), color='red', label='среднее')
    ax[i].axvline(np.median(mas[i]), color='black', linestyle='--', label='медиана')
    ax[i].set_title(names[i])
    ax[i].set_xlabel('значение, усл. ед.')
    ax[i].set_ylabel('число наблюдений')
    ax[i].set_xlim(lo, hi)
    ax[i].legend()
f.suptitle('a, b, c: 20 интервалов')
f.tight_layout()
f.savefig('grafik1.png', dpi=150)
plt.close(f)

kol_bins = [5, 15, 40]
f, ax = plt.subplots(1, 3, figsize=(15, 5))
for i in range(3):
    bins = np.linspace(min(c), max(c), kol_bins[i] + 1)
    ax[i].hist(c, bins=bins, color='green', edgecolor='black')
    ax[i].set_title(str(kol_bins[i]) + ' интервалов')
    ax[i].set_xlabel('значение, усл. ед.')
    ax[i].set_ylabel('число наблюдений')
    ax[i].set_xlim(min(c), max(c))
f.suptitle('выборка c')
f.tight_layout()
f.savefig('grafik2.png', dpi=150)
plt.close(f)

print()
print('график 2')
print('5 интервалов - мало деталей')
print('15 и 40 - больше деталей, видны случайные неровности')
print('два скопления около -2 и 2 остаются')

txt = []
for n in kol:
    txt.append(str(n) + ' (' + str(round(n / len(d) * 100, 1)) + '%)')

plt.figure(figsize=(8, 5))
plt.bar(vid, kol, color=color)
for i in range(3):
    plt.text(i, kol[i] + 1, txt[i], ha='center')
plt.ylim(0, max(kol) + 10)
plt.title('сколько цветов каждого вида')
plt.xlabel('вид')
plt.ylabel('число цветов, шт.')
plt.tight_layout()
plt.savefig('grafik3.png', dpi=150)
plt.close()

t['text'] = txt
p = px.bar(t, x='species', y='count', text='text', title='сколько цветов каждого вида')
p.update_traces(textposition='outside')
p.update_xaxes(title_text='вид')
p.update_yaxes(title_text='число цветов, шт.', range=[0, max(kol) + 10])
p.write_html('grafik3.html', include_plotlyjs=True)

print()
print('столбцы сравнивают виды')
print('гистограмма делит числа на интервалы')

plt.figure(figsize=(8, 5))
plt.boxplot(gr, whis=1.5)
plt.xticks([1, 2, 3], vid)
plt.title('длина лепестка по видам')
plt.xlabel('вид')
plt.ylabel('длина лепестка, см')
plt.tight_layout()
plt.savefig('grafik4.png', dpi=150)
plt.close()

print()
print('график 4')
print('линия в ящике - медиана, высота - iqr')
print(tab2[['median', 'q25', 'q75', 'iqr']].round(4).to_string())
print('усы идут до крайних точек в границах q25 - 1.5 * iqr и q75 + 1.5 * iqr')
print('точки за этими границами показаны отдельно')

plt.figure(figsize=(8, 5))
for i in range(3):
    x = d[d['species'] == vid[i]]
    plt.scatter(x['petal_length'], x['petal_width'], color=color[i], label=vid[i])
plt.title('длина и ширина лепестка')
plt.xlabel('длина лепестка, см')
plt.ylabel('ширина лепестка, см')
plt.legend()
plt.tight_layout()
plt.savefig('grafik5.png', dpi=150)
plt.close()

p = px.scatter(d, x='petal_length', y='petal_width', color='species', title='длина и ширина лепестка')
p.update_xaxes(title_text='длина лепестка, см')
p.update_yaxes(title_text='ширина лепестка, см')
p.update_layout(legend_title_text='вид')
p.write_html('grafik5.html', include_plotlyjs=True)
print()
print('график 5')
print('setosa стоит отдельно')
print('versicolor и virginica частично смешиваются')

r = d[cols].corr(method='pearson')
r.to_csv('corr.csv')
print()
print('корреляции')
print(r.round(2).to_string())

p = px.imshow(r, text_auto='.2f', zmin=-1, zmax=1, color_continuous_scale=['blue', 'white', 'red'], title='корреляции')
p.update_xaxes(title_text='признак')
p.update_yaxes(title_text='признак')
p.update_layout(width=850, height=650)
p.write_html('grafik6.html', include_plotlyjs=True)

best = 0
name1 = ''
name2 = ''
for i in range(4):
    for j in range(i + 1, 4):
        if abs(r.iloc[i, j]) > best:
            best = abs(r.iloc[i, j])
            name1 = cols[i]
            name2 = cols[j]
print()
print('самая сильная связь:', name1, name2)
print('корреляция:', round(r.loc[name1, name2], 4))
print('это пара с графика 5')
print('во всей выборке длинные лепестки обычно шире')

plt.figure(figsize=(9, 6))
for i in range(3):
    x = sorted(mas[i])
    n = len(x)
    xx = [lo - 0.5]
    yy = [0]
    for k in range(n):
        xx.append(x[k])
        yy.append((k + 1) / n)
    xx.append(hi + 0.5)
    yy.append(1)
    plt.step(xx, yy, where='post', color=color[i], label=names[i])
    plt.axvline(np.median(x), color=color[i], linestyle='--', label='медиана ' + names[i])
plt.axhline(0.5, color='gray', linestyle=':', label='доля 0.5')
plt.xlim(lo - 0.5, hi + 0.5)
plt.ylim(0, 1.02)
plt.title('функции распределения a, b, c')
plt.xlabel('значение, усл. ед.')
plt.ylabel('накопленная доля')
plt.legend()
plt.tight_layout()
plt.savefig('grafik8a.png', dpi=150)
plt.close()

plt.figure(figsize=(9, 6))
for i in range(3):
    x = sorted(gr[i])
    n = len(x)
    xx = [0]
    yy = [0]
    for k in range(n):
        xx.append(x[k])
        yy.append((k + 1) / n)
    xx.append(8)
    yy.append(1)
    plt.step(xx, yy, where='post', color=color[i], label=vid[i])
    plt.axvline(np.median(x), color=color[i], linestyle='--', label='медиана ' + vid[i])
plt.axvline(4, color='black', linestyle=':', label='4 см')
plt.axhline(0.5, color='gray', linestyle=':', label='доля 0.5')
plt.xlim(0, 8)
plt.ylim(0, 1.02)
plt.title('функции распределения длины лепестка')
plt.xlabel('длина лепестка, см')
plt.ylabel('накопленная доля внутри вида')
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig('grafik8b.png', dpi=150)
plt.close()
print()
print('по графику: длина до 4 см включительно')
print('setosa - примерно 100%, versicolor - 30%, virginica - 0%')
print('теперь считаем точно')
doli = []
for i in range(3):
    n = 0
    for x in gr[i]:
        if x <= 4:
            n = n + 1
    dolya = n / len(gr[i])
    doli.append(dolya)
    print(vid[i], n, 'из', len(gr[i]), '=', round(dolya * 100, 1), '%')
pd.DataFrame({'species': vid, 'share': doli}).to_csv('doli.csv', index=False)

print('медианы стоят около уровня 0.5')
print('при скачке 0.5 может быть между ступеньками')
print('a больше собрана около 0, b растет примерно ровно')
print('c быстро растет около -2 и 2, между ними почти не растет')
print('setosa левее: у нее лепестки короче')
print('где линия растет быстрее, там больше близких значений')

print()
print('выводы')
print('a: одно скопление около 0, график 1')
print('среднее:', round(np.mean(a), 4), 'std:', round(np.std(a, ddof=1), 4))
print('c: два скопления, графики 1 и 2')
print('среднее:', round(np.mean(c), 4), 'std:', round(np.std(c, ddof=1), 4))
print('среднее c около 0, но основные группы около -2 и 2')
print('у setosa лепестки короче, графики 4 и 5')
print('медианы по видам, см')
print(tab2['median'].round(4).to_string())
print('длина и ширина связаны во всей выборке, графики 5 и 6')
print('корреляция:', round(r.loc['petal_length', 'petal_width'], 4))
print('это не значит, что длина вызывает рост ширины')
print()
print('гипотеза 1: по длине лепестка можно узнать setosa и на новых данных')
print('почему: на графике 5 она отдельно, в таблице у нее меньше медиана')
print('проверка: взять новые цветы и сравнить длины по видам')
print()
print('гипотеза 2: внутри вида связь длины и ширины может быть слабее')
print('почему: на графике 5 видны отдельные группы')
print('проверка: посчитать корреляции по видам и нарисовать точки отдельно')

x = gr[0]
n = len(x)
sr = np.mean(x)
med = np.median(x)
sr_list = []
med_list = []

for i in range(1000):
    z = np.random.choice(x, size=n, replace=True)
    sr_list.append(np.mean(z))
    med_list.append(np.median(z))

t = pd.DataFrame({'mean': sr_list, 'median': med_list})
t.to_csv('butstrep.csv', index=False)
print()
print('бутстреп setosa')
print('цветов:', n)
print('среднее:', round(sr, 4))
print('медиана:', round(med, 4))
print('1000 повторений, первые строки')
print(t.head())

lo2 = min(min(sr_list), min(med_list)) - 0.01
hi2 = max(max(sr_list), max(med_list)) + 0.01
bins = np.linspace(lo2, hi2, 21)
f, ax = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
ax[0].hist(sr_list, bins=bins, color='blue', edgecolor='black')
ax[0].axvline(sr, color='red', label='исходное среднее')
ax[0].set_title('средние')
ax[0].set_xlabel('средняя длина лепестка, см')
ax[0].set_ylabel('число повторений')
ax[0].legend()
ax[1].hist(med_list, bins=bins, color='green', edgecolor='black')
ax[1].axvline(med, color='red', label='исходная медиана')
ax[1].set_title('медианы')
ax[1].set_xlabel('медиана длины лепестка, см')
ax[1].set_ylabel('число повторений')
ax[1].legend()
f.suptitle('setosa: 1000 повторений')
f.tight_layout()
f.savefig('grafik9.png', dpi=150)
plt.close(f)

s1 = np.std(sr_list, ddof=1)
s2 = np.std(med_list, ddof=1)
print('std средних:', round(s1, 6))
print('std медиан:', round(s2, 6))
print('размах средних:', round(max(sr_list) - min(sr_list), 6))
print('размах медиан:', round(max(med_list) - min(med_list), 6))
if s1 > s2:
    print('здесь среднее меняется сильнее по std')
else:
    print('здесь медиана меняется сильнее по std')
print('это вывод только для этого вида и этих повторений')
print()
print('готово')
