import pandas as pd  # tables for reading the results CSVs
import streamlit as st  # the web app framework for the demo
import core  # our own code: classifiers, checker and profiles
from core import ACTIONS, ROOT, Grant, check, keyword, resource_for, train  # the pieces the demo needs from core.py
st.set_page_config(page_title='AWS task classification research',layout='wide')  # browser tab title, wide layout
st.title('Task classification and JIT access decisions')  # the big heading at the top
st.caption('Moiz Ahmad B01841891 | Local synthetic research simulation | No AWS operations')  # the small line under the title
# load() — trains the approved model once on the training split and keeps it in
# memory, so the demo page stays fast instead of retraining on every click.
@st.cache_resource  # train the model once and reuse it, so the page stays fast
def load(): return train()  # train the approved model on the training split
data,model=load()  # the full data and the trained model, ready for the demo
tab1,tab2,tab3=st.tabs(['Live demonstration','Measured results','Dataset and limitations'])  # three tabs across the top
with tab1:  # --- Tab 1: Live demonstration ---
    text=st.text_input('Task request','Please stop the instance now')  # a box to type a request, with a default example
    method=st.selectbox('Classifier',['Keyword','TFIDF_LR'])  # choose the classifier
    if method=='Keyword': pred=keyword(text)  # keyword: always proposes one action
    else: pred=model.predict([text])[0]  # TF-IDF: always proposes one action
    st.write('Proposed action:',pred)  # show the proposed action on screen
    if method!='Keyword': st.write('Maximum model probability (not a security guarantee):',float(model.predict_proba([text]).max()))  # show the model's confidence (TF-IDF only)
    allowed=st.multiselect('Trusted allowed actions',ACTIONS,default=['ec2:StopInstances'])  # pick which actions the grant allows
    # The three resources the demo can use, shown as readable labels that map
    # to the real resource names. Picking from a list means no typing and no
    # memorising, and the choice stays yours, not the classifier's.
    RESOURCES={'S3 file - arn:aws:s3:::demo-bucket/report.txt':'arn:aws:s3:::demo-bucket/report.txt','S3 bucket - arn:aws:s3:::demo-bucket':'arn:aws:s3:::demo-bucket','EC2 instance - arn:aws:ec2:eu-west-2:000000000000:instance/i-demo':'arn:aws:ec2:eu-west-2:000000000000:instance/i-demo'}  # label -> real resource name
    target=RESOURCES[st.selectbox('Requested resource',list(RESOURCES),index=2)]  # pick the resource the request is about
    trusted=RESOURCES[st.selectbox('Trusted resource',list(RESOURCES),index=2)]  # pick the resource the grant actually allows
    approved=st.checkbox('Approved',True)  # tick this if the grant was approved
    now=st.number_input('Simulated current time',value=50.0)  # the "now" used by the checker
    start=st.number_input('Grant starts at',value=0.0)  # when the grant starts
    end=st.number_input('Grant expires at',value=100.0)  # when the grant expires
    result=check(pred,target,Grant(frozenset(allowed),frozenset([trusted]),approved,start,end),now)  # run the checker on the proposed action
    (st.success if result.allowed else st.error)(('ALLOW: ' if result.allowed else 'DENY: ')+result.reason)  # green ALLOW box or red DENY box, with the reason
    st.warning('The checker validates permission, not the meaning of the sentence. Try negation with a broad grant.')  # hint: try "Do not stop the instance"
with tab2:  # --- Tab 2: Measured results ---
    if (ROOT/'results/classification_metrics.csv').exists():  # only show results if evaluate.py has been run
        st.subheader('1. Classification results on the fixed test set')  # plain heading: what this table is
        st.write('How often each method picked the right action, on the 64 test requests it had never seen (phrase families 6-7). Accuracy 1.0 would mean every request right.')  # one-line explanation of the table
        st.dataframe(pd.read_csv(ROOT/'results/classification_metrics.csv'))  # the fixed-split scores table
        st.subheader('2. Security results: what the mistakes did to access decisions')  # plain heading: what this table is
        st.write('Each of the 64 test requests was checked against 7 different grants, so 448 decisions per method. This table counts how often a wrong guess was allowed through and how often a right guess was blocked.')  # one-line explanation of the table
        st.dataframe(pd.read_csv(ROOT/'results/security_summary.csv'))  # the security counts table
        st.subheader('3. Grouped cross-validation results (all 256 requests)')  # plain heading: what this table is
        st.write('Each method was tested four times, each time on a different pair of phrase families, and the four scores were averaged. This is the fairer picture of how each method does on new wording.')  # one-line explanation of the table
        if (ROOT/'results/cv_metrics.csv').exists(): st.dataframe(pd.read_csv(ROOT/'results/cv_metrics.csv'))  # show the grouped-CV table if its file exists
        st.subheader('4. Paired difference between the two methods')  # plain heading: what this table is
        st.write('TF-IDF accuracy minus keyword accuracy, with a confidence interval. A negative number means the keyword method scored higher on that protocol.')  # one-line explanation of the table
        if (ROOT/'results/paired_difference.csv').exists(): st.dataframe(pd.read_csv(ROOT/'results/paired_difference.csv'))  # show the paired-difference table if its file exists
        st.subheader('5. Keyword coverage: how many requests contained a keyword')  # plain heading: what this table is
        st.write('The share of requests that contained at least one word from the keyword list, in the training set, in the test set and overall. The test set is low because families 6-7 use new wording.')  # one-line explanation of the table
        if (ROOT/'results/keyword_coverage.csv').exists(): st.dataframe(pd.read_csv(ROOT/'results/keyword_coverage.csv'))  # show the coverage table if its file exists
        st.subheader('6. Security results when the model is allowed to refuse')  # plain heading: what this table is
        st.write('What happens to the access decisions when TF-IDF refuses to answer the requests it is least sure about, instead of guessing. This is the abstention extension from Chapter 7.')  # one-line explanation of the table
        if (ROOT/'results/abstention_security.csv').exists(): st.dataframe(pd.read_csv(ROOT/'results/abstention_security.csv'))  # show the abstention-security table if its file exists
        st.subheader('7. Confusion matrices: which actions each method mixed up')  # plain heading: what these pictures are
        st.write('Each row is the true action and each column is the action the method proposed. Numbers on the diagonal are correct guesses; numbers off the diagonal are mix-ups.')  # one-line explanation of the pictures
        for name in ['Keyword','TFIDF_LR']: st.image(str(ROOT/'results'/(name+'_confusion.png')))  # the two confusion-matrix pictures
        st.subheader('8. Challenge cases: the 12 hard requests')  # plain heading: what this table is
        st.write('Requests that break the normal pattern: sentences saying "do not", one request with two actions, and words the methods never saw in training.')  # one-line explanation of the table
        st.dataframe(pd.read_json(ROOT/'results/challenge_results.json'))  # the 12 challenge cases and their predictions
        st.download_button('Download security cases',(ROOT/'results/security_cases.csv').read_bytes(),'security_cases.csv')  # a button to download the security cases
    else: st.info('Run python evaluate.py first.')  # if there are no results yet, tell the user to run evaluate.py
with tab3:  # --- Tab 3: Dataset and limitations ---
    st.dataframe(data)  # show all 256 requests in a table
    st.write('256 synthetic requests; 192 train and 64 held out (fixed split) plus grouped 4-fold CV over all 64 phrase families. Challenge cases are qualitative. Rules and ML both force one of eight actions. No IAM emulation, authentication or AWS execution.')  # one line explaining the data and the limits of the study
