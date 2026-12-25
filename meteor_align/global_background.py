"""全局一阶色差候选；只在独立检查通过后允许后续接入渲染。"""
from .i18n import tr
import numpy as np


def basis(positions):
    return np.column_stack((np.ones(len(positions)),np.asarray(positions)*2-1))


def measure(samples,masks,positions,baseline,coefficients,selection=None):
    b=basis(positions);rows=[];before_all=[];after_all=[]
    for i in range(len(samples)):
        for j in range(i+1,len(samples)):
            valid=masks[i]&masks[j]
            if selection is not None:valid=valid&selection
            ids=np.flatnonzero(valid)
            if len(ids)<40:continue
            before=samples[i][ids]-samples[j][ids]+baseline[i]-baseline[j]
            after=samples[i][ids]-samples[j][ids]+b[ids]@(coefficients[i]-coefficients[j])
            before_all.extend(abs(before).ravel());after_all.extend(abs(after).ravel())
            rows.append(dict(source=i,target=j,count=len(ids),before_rgb=np.median(abs(before),axis=0).tolist(),after_rgb=np.median(abs(after),axis=0).tolist()))
    return dict(pairs=rows,before=float(np.median(before_all)) if rows else None,after=float(np.median(after_all)) if rows else None)


def fit_global(samples,masks,positions,baseline,candidate_pairs,anchor,regularization=0.):
    if not np.isfinite(regularization) or regularization<0:raise ValueError(tr('约束强度无效'))
    n=len(samples);b=basis(positions)
    train=(np.floor(np.asarray(positions)*16).astype(int).sum(axis=1)%2)==0
    columns=[k for k in range(n*3) if k//3!=anchor]
    blocks=[];values=[]
    for i,j in candidate_pairs:
        ids=np.flatnonzero(masks[i]&masks[j]&train)
        if len(ids)<40:continue
        # 每对重叠总权重相同，避免大面积重叠压过其余关系。
        a=np.zeros((len(ids),n*3));a[:,3*i:3*i+3]=b[ids];a[:,3*j:3*j+3]=-b[ids]
        blocks.append(a[:,columns]/np.sqrt(len(ids)))
        values.append((samples[j][ids]-samples[i][ids])/np.sqrt(len(ids)))
    if not blocks:return None,dict(status='rejected',reason='no_training_equations')
    a=np.concatenate(blocks);target=np.concatenate(values)
    rank=int(np.linalg.matrix_rank(a));condition=float(np.linalg.cond(a))
    report=dict(rank=rank,unknowns=len(columns),condition=condition,anchor=anchor,regularization=regularization)
    if rank<len(columns) or condition>10000:
        return None,dict(report,status='rejected',reason='rank_or_condition')
    # 相对现有常量模型的软先验：优先抑制梯度，同时轻约束常量漂移。
    # 先检查原始数据秩，不能用先验掩盖断开的重叠关系。
    prior=np.zeros((n,3,3));prior[:,0]=baseline
    diagonal=np.sqrt(regularization)*np.array([.1 if k%3==0 else 1. for k in columns])
    penalty=np.diag(diagonal);prior_target=prior.reshape(n*3,3)[columns]*diagonal[:,None]
    def solve(matrix,rhs):
        return np.linalg.lstsq(np.vstack((matrix,penalty)),np.concatenate((rhs,prior_target)),rcond=None)[0]
    solution=solve(a,target)
    for _ in range(4):
        residual=target-a@solution
        scale=np.maximum(1e-3,1.4826*np.median(abs(residual-np.median(residual,axis=0)),axis=0))
        for c in range(3):
            root=np.sqrt(np.minimum(1.,1.5*scale[c]/np.maximum(abs(residual[:,c]),1e-9)))
            solution[:,c]=np.linalg.lstsq(np.vstack((a*root[:,None],penalty)),np.concatenate((target[:,c]*root,prior_target[:,c])),rcond=None)[0]
    full=np.zeros((n*3,3));full[columns]=solution;full=full.reshape(n,3,3)
    base=np.zeros_like(full);base[:,0]=baseline
    corners=basis(np.array([[0,0],[0,1],[1,0],[1,1]]))
    report['full_canvas_max_abs']=float(np.max(abs(np.einsum('pk,nkc->npc',corners,full))))
    report['trials']=[]
    for strength in (1.,.5,.25,.125,.0625,.03125):
        model=base+strength*(full-base)
        maximum=float(np.max(abs(np.einsum('pk,nkc->npc',corners,model))))
        if maximum>4096:
            report['trials'].append(dict(strength=strength,canvas_max_abs=maximum,reason='offset_limit'));continue
        score=measure(samples,masks,positions,baseline,model,train)
        worsened=sum(np.any(np.array(p['after_rgb'])>np.array(p['before_rgb'])+32) for p in score['pairs'])
        conflicts=[dict(source=p['source'],target=p['target'],before_rgb=p['before_rgb'],after_rgb=p['after_rgb']) for p in score['pairs'] if np.any(np.array(p['after_rgb'])>np.array(p['before_rgb'])+32)]
        report['trials'].append(dict(strength=strength,canvas_max_abs=maximum,before=score['before'],after=score['after'],worsened_pairs=int(worsened),conflicts=conflicts))
        if score['pairs'] and all(np.all(np.array(p['after_rgb'])<=np.array(p['before_rgb'])+32) for p in score['pairs']) and score['after']<.95*score['before']:
            return model,dict(report,status='candidate',strength=strength,canvas_max_abs=maximum,training=score,coefficients_rgb=model.tolist())
    return None,dict(report,status='rejected',reason='no_bounded_training_improvement')


def fit_regularized_global(samples,masks,positions,baseline,candidate_pairs,anchor):
    attempts=[]
    # 固定列表，训练集选择第一个通过全部保护的候选，最终检查失败不得回到这里重试。
    for regularization in (.01,.1,1.,10.):
        model,report=fit_global(samples,masks,positions,baseline,candidate_pairs,anchor,regularization)
        attempts.append(report)
        if model is not None:
            return model,dict(report,regularization_attempts=attempts,selection='first training-approved regularization; no validation retries')
    return None,dict(status='rejected',reason='no_regularized_training_candidate',regularization_attempts=attempts)


def validate_global(samples,masks,positions,baseline,model):
    score=measure(samples,masks,positions,baseline,model)
    accepted=bool(score['pairs']) and score['after']<.95*score['before'] and all(np.all(np.array(p['after_rgb'])<=np.array(p['before_rgb'])+64) for p in score['pairs'])
    return dict(status='accepted' if accepted else 'rejected',score=score,scope='new sample positions on same images; spatial correlation remains; no retry on this check')
