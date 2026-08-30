import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
import pickle
from sklearn.ensemble import RandomForestClassifier


st.set_page_config(page_title='NABIL_Iris' , page_icon='🐍')



if 'iris_model' not in st.session_state:

    with open(r'iris_model.pkl' , 'rb') as f:

        st.session_state['iris_model'] = pickle.load(f)


if 'data' not in st.session_state:

    st.session_state['data'] = pd.read_csv('iris.csv')



side_bar = st.sidebar

with side_bar:
    select_page = st.selectbox(label='Select Page' , options=['Over View' , 'Model' , 'Visualization'])



if select_page == 'Over View':
    st.title('Hello Nabil')
    st.title('nabil please input the features to the model')



elif select_page == 'Model':

    col1 , col2 = st.columns(2)

    with col1:
        x1 = st.number_input(label='x1',min_value=4.3, max_value=7.9,step = .1)
        x2 = st.number_input(label='x2',min_value=2.0, max_value=4.4,step = .1)


    with col2:

        x3 = st.slider(label='x3',min_value=1.0, max_value=6.9,step = .1)
        x4 = st.slider(label='x4',min_value=0.0, max_value=2.5,step = .1)


    flower_case = [[x1,x2,x3,x4]]


    if st.button(label='Predict'):


        pred = st.session_state['iris_model'].predict(flower_case)

        map = {0:'setosa',
                1:'versicolor',
                2:'virginica'}

        st.success(f'the flower type is : {map[pred[0]]}')



elif select_page == 'Visualization':

    tab1,tab2 = st.tabs(['Box plot' , 'Histogram'])

    with tab1:
        X = st.session_state['data']

        fig, axes = plt.subplots(2, 2, figsize=(8, 6))

        sns.boxplot(data=X, x='sepal length (cm)', ax=axes[0, 0])
        axes[0, 0].set_title('Sepal Length')

        sns.boxplot(data=X, x='sepal width (cm)', ax=axes[0, 1])
        axes[0, 1].set_title('Sepal Width')

        sns.boxplot(data=X, x='petal length (cm)', ax=axes[1, 0])
        axes[1, 0].set_title('Petal Length')

        sns.boxplot(data=X, x='petal width (cm)', ax=axes[1, 1])
        axes[1, 1].set_title('Petal Width')

        plt.tight_layout()

        st.pyplot(fig)


    with tab2:
        fig, axes = plt.subplots(2, 2, figsize=(8, 6))

        sns.histplot(data=X, x='sepal length (cm)', ax=axes[0, 0])
        axes[0, 0].set_title('Sepal Length')

        sns.histplot(data=X, x='sepal width (cm)', ax=axes[0, 1])
        axes[0, 1].set_title('Sepal Width')

        sns.histplot(data=X, x='petal length (cm)', ax=axes[1, 0])
        axes[1, 0].set_title('Petal Length')

        sns.histplot(data=X, x='petal width (cm)', ax=axes[1, 1])
        axes[1, 1].set_title('Petal Width')

        plt.tight_layout()
        st.pyplot(fig)
