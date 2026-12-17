c = cotl1
display(Markdown(f"""
| Вопрос из ноутбука 01 | Объяснение, найденное здесь | Ключевые числа (этот запуск) |
|---|---|---|
| Почему COTL1 g2 так силён на карте (ячейка 28)? | В основном это **не** биология COTL1: g2 подавляет другие гены (off-target CRISPRi), а её клетки немного глубже. | сигнал g2 {c.loc['g2', 'signal']:.2f} против g1 {c.loc['g1', 'signal']:.2f}, g4 {c.loc['g4', 'signal']:.2f}; частных снижений у g2 {int((private[g2] < -5).sum())}; сайт с 2 несовпадениями в промоторе TTLL12 (z {private[g2]['TTLL12']:.0f}) |
| Почему `same` ≈ 1 у многих генов? | При N = 120 вектор шума длиннее ответа большинства guides; `same` предсказывается одним отношением сигнал/шум. | r = {r:.3f} по 64 guides; у {int((guides.signal == 0).sum())} guides сигнал не обнаруживается |
| Почему `other` бывает больше 1? | Это среднее 100 перекрывающихся разбиений одних и тех же клеток; у guides без сигнала значения разбросаны вокруг 1. | COTL1 g1↔g2 {pair_matrix.iloc[0, 1]:.3f} |
| Почему `pool_gain` у MGAT4B ≈ 0? | Ответ есть только у одной guide; общего нет, и объединению не к чему стягивать. | gain {panel_arms.loc['MGAT4B', 'pool_gain']:+.4f}; диапазон перестановок от {null_summary.loc['MGAT4B', 'gain_null_min']:+.3f} до {null_summary.loc['MGAT4B', 'gain_null_max']:+.3f} |
| Почему E у RPL29 ≈ 0? | Все четыре guides делят большой сдвиг вниз, связанный с глубиной (меньше UMI); после поправки `same` растёт. | same {depth_compare.loc['RPL29', 'same']:.3f} → {depth_compare.loc['RPL29', 'same_adj']:.3f} |
| Какие значения E выживают? | Поправка на глубину убирает бóльшую часть E у EPB41L2, MPG, GNG5, COTL1; у PDHA1, STK24, SH3KBP1, CTBP1 оно сохраняется. | PDHA1 E {depth_compare.loc['PDHA1', 'E']:.3f} → {depth_compare.loc['PDHA1', 'E_adj']:.3f}; MPG {depth_compare.loc['MPG', 'E']:.3f} → {depth_compare.loc['MPG', 'E_adj']:.3f} |
| Описывает ли медиана подавления каждый ген? | Нет: guides одной мишени различаются более чем на 2 log2. | COTL1 g1 {c.loc['g1', 'target_log2']:.2f} против g4 {c.loc['g4', 'target_log2']:.2f} |
"""))
