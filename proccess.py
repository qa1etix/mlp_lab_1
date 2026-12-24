import numpy as np
import pandas as pd

def process(df):
    # Feature Engineering
    df[["Group", "Id"]]           = df["PassengerId"].str.split('_', expand=True)
    df[["FirstName", "LastName"]] = df["Name"].str.split(' ', expand=True)
    df["GroupSize"]               = df.groupby("Group")["Group"].transform('count')
    df["InGroup"]                 = df["GroupSize"] > 1

    # Обработка пропусков
    any_isna = df[df.isna().any(axis=1)]
    for index, row in any_isna.iterrows():
        group_i     = row["Group"]
        group_size  = row["GroupSize"]
        cabin       = row["Cabin"]
        home_planet = row["HomePlanet"]
        destination = row["Destination"]
        last_name   = row["LastName"]

        def nullcheck(col: str): return True if pd.isnull(col) else False

        group_members = df[(df["Group"] == group_i)]
        # Неизвестна кабина
        # В группе
        if nullcheck(cabin):
            if group_size > 1:
                # Восстановление с помощью кабины некого члена группы

                known_cabins = group_members["Cabin"].dropna()
                if not known_cabins.empty:
                    df.loc[index, "Cabin"] = known_cabins.mode().iloc[0]
            
            # Не в группе
            elif group_size == 1:

                # Известна фамилия, ищем однофамильцев с известной кабиной
                if nullcheck(last_name) == False:
                    same_last_name = df[df["LastName"] == last_name]
                    known_cabins = same_last_name['Cabin'].dropna()
                    if not known_cabins.empty:
                        df.loc[index, 'Cabin'] = known_cabins.mode().iloc[0]

        # Нет домашней планеты

        if nullcheck(home_planet):
            # В группе
            if group_size > 1:
                known_planets = group_members["HomePlanet"].dropna()
                if not known_planets.empty:
                    df.loc[index, "HomePlanet"] = known_planets.mode().iloc[0]
            # Не в группе
            elif group_size == 1:
                # По фамилии
                if nullcheck(last_name) == False:
                    same_last_name = df[df["LastName"] == last_name]
                    known_planets = same_last_name["HomePlanet"].dropna()
                    if not known_planets.empty:
                        df.loc[index, "HomePlanet"] = known_planets.mode().iloc[0]
        # Нет Destination
        if nullcheck(destination):
            # В группе 
            if group_size > 1:
                known_dests = group_members["Destination"].dropna()
                if not known_dests.empty:
                    df.loc[index, "Destination"] = known_dests.mode().iloc[0]
            # Не в группе
            elif group_size == 1:
                if nullcheck(last_name) == False:
                    same_last_name = df[df["LastName"] == last_name]
                    known_dests = same_last_name["Destination"].dropna()
                    if not known_dests.empty:
                        df.loc[index, "Destination"] = known_dests.mode().iloc[0]

    # Простая обработка остальных пропусков и тех, что не были заполнены каскадом ранее
    df[["Deck", "Num_cabin", "Side"]] = df["Cabin"].str.split('/', expand=True)
    df["Num_cabin"] = pd.to_numeric(df["Num_cabin"], errors="coerce")
    df = df.drop(columns=["Cabin", "LastName", "Group", "Id", "GroupSize", "Name", "PassengerId", "FirstName"])

    numeric_features = list(df.select_dtypes(include='number'))
    categorical_features = list(df.select_dtypes(exclude='number'))
    for feature in categorical_features:
        if not df[feature].dropna().empty: 
            most_frequent = df[feature].dropna().value_counts().index[0]
            df[feature] = df[feature].fillna(most_frequent)

    for feature in numeric_features:
        median_value = df[feature].dropna().median()
        df[feature] = df[feature].fillna(median_value)

    for col in ["CryoSleep", "VIP", "InGroup"]:
      if col in df.columns:
        df[col] = df[col].astype(int)

    if "Side" in df.columns:
      df["Side"] = (df["Side"] == "S").astype(int)

    #print(f"Колличество нулей в Deck: {df['Deck'].isna().sum()}")
    #print(f"Колличество нулей в Num_Cabin: {df['Num_cabin'].isna().sum()}")
    #print(f"Колличество нулей в HomePlanet: {df['HomePlanet'].isna().sum()}")
    #print(f"Колличество нулей в Age: {df['Age'].isna().sum()}")
    #print(f"Колличество нулей в CryoSleep: {df['CryoSleep'].isna().sum()}")
    #print(f"Колличество нулей в Destination: {df['Destination'].isna().sum()}")
    #print(f"Колличество нулей в VIP: {df['VIP'].isna().sum()}")
    #print(f"В целом нулей : \n {df[df.isna().any(axis=1)].count()}")

    #df.info()

    return df