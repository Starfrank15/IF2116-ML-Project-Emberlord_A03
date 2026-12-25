# Protokol Deterministik & Random State
- Seluruh komponen stokastik (`Ridge`, `RandomForestRegressor`, `GradientBoostingRegressor`, `permutation_importance`, dan `numpy.random.seed`) dikunci menggunakan **`RANDOM_STATE = 42`**.
- Pembagian data dilakukan secara **kronologis murni (70% : 15% : 15%)** tanpa pengacakan baris (*no shuffling*).
