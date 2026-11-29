"""Export exploratory graphs for the report, on the processed dataset."""
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.common import DATA, GRAPHS, TARGET

def save(fig,name):
    fig.tight_layout(); fig.savefig(GRAPHS/(name+'.png'),dpi=135); plt.close(fig)
def run():
    d=pd.read_csv(DATA)
    fig,ax=plt.subplots(); ax.hist(d[TARGET],bins=30); ax.set(title='Salary distribution',xlabel='Annual USD',ylabel='Count'); save(fig,'salary_distribution')
    for c in ['job_title','location','skills','experience_level','experience_years']:
        if c not in d: continue
        fig,ax=plt.subplots(figsize=(8,5)); d.groupby(c)[TARGET].median().sort_values().tail(15).plot.barh(ax=ax); ax.set(title=f'Median salary by {c}',xlabel='Annual USD'); save(fig,c+'_salary')
    if 'experience_level' in d:
        levels=['EN','MI','SE','EX']
        fig,ax=plt.subplots(); d.experience_level.value_counts().reindex(levels,fill_value=0).plot.bar(ax=ax,color='#167d91'); ax.set(title='Experience level distribution',xlabel='Experience level',ylabel='Records'); save(fig,'experience_distribution')
        fig,ax=plt.subplots(); d.boxplot(column=TARGET,by='experience_level',ax=ax,grid=False); fig.suptitle(''); ax.set(title='Experience level vs salary',xlabel='Experience level',ylabel='Annual USD'); save(fig,'experience_scatter')
    if 'remote_ratio' in d:
        fig,ax=plt.subplots(); d.groupby('remote_ratio')[TARGET].median().plot.bar(ax=ax,color='#167d91'); ax.set(title='Remote work ratio vs salary',xlabel='Remote work (%)',ylabel='Median annual USD'); save(fig,'remote_ratio_salary')
    if 'experience_years' in d:
        fig,ax=plt.subplots(); ax.hist(d.experience_years,bins=16); ax.set(title='Experience distribution',xlabel='Years'); save(fig,'experience_distribution')
        fig,ax=plt.subplots(); ax.scatter(d.experience_years,d[TARGET],alpha=.25,s=10); ax.set(title='Experience vs salary',xlabel='Years',ylabel='Annual USD'); save(fig,'experience_scatter')
    corr=d.select_dtypes('number').corr(); fig,ax=plt.subplots(figsize=(6,5)); im=ax.imshow(corr,vmin=-1,vmax=1,cmap='coolwarm'); ax.set_xticks(range(len(corr)),corr.columns,rotation=35,ha='right'); ax.set_yticks(range(len(corr)),corr.columns); fig.colorbar(im,ax=ax)
    for i in range(len(corr)):
        for j in range(len(corr)): ax.text(j,i,f'{corr.iloc[i,j]:.2f}',ha='center',va='center')
    save(fig,'correlation')
    print(d[TARGET].describe().to_string())
if __name__=='__main__': run()
