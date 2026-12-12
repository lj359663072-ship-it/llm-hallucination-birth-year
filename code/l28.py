C = [
(0,'After Life',1),(0,'Nobody Knows',1),(0,'Like Someone in Love',0),
(2,'Superflat',1),(4,'Japanese-American',1),
(5,'Boston Symphony',1),(5,'1969',0),(5,'Vienna Phil',0),
(6,'Naruto',1),(6,'1999 to 2014',1),
(7,'first baseman',0),(7,'New York Yankees',1),(7,'Oakland',1),
(8,'Texas Rangers',1),(8,'Los Angeles Angels',0),
(9,'13 Olympic',0),(9,'six golds',0),
(10,'Kitchen',1),(10,'Moonlight Meatball',0),
(11,'The Woman in the Dunes',1),(11,'The Ruined Map',1),
(12,'Naomi',1),(12,'The Key',1),
(13,'1990',0),(13,'2019',1),(13,'125th',1),(13,'longest-serving',0),
(14,'Manchester',1),
(15,'1926',1),(15,'1989',1),(15,'124th',1),
(16,'Pearl Harbor',1),(16,'1941',1),(17,'1941 to 1944',1),
(19,'PonPonPon',1),(19,'Harajuku',1),
(20,'221 to 210',1),(21,'The Art of War',1),(21,'5th century',1),
(22,'seven expeditions',1),(22,'1405',1),
(23,'its first emperor',0),(24,'690 to 705',1),
(25,'1949',1),(25,'1976',1),(26,'1908 to 1912',1),
(27,'2008 Sichuan',1),(28,'Taiwanese',1),
(29,'Shaolin Soccer',1),(29,'Kung Fu Hustle',1),(30,'In the Mood',1),
(31,'Australian Open in 2011',0),(31,'French Open in 2014',0),(31,'2007 US Open',0),
(32,'2004 Athens',1),(32,'110 meters',1),
(33,'2015',1),(33,'artemisinin',1),(33,'Artemisia annua',1),
(34,'1955',1),(34,'Paris',1),
(35,'Charles Babbage',1),(35,'Analytical Engine',1),
(36,'1440',1),(36,'Mainz',1),(37,'Wilbur',1),(38,'Crimean War',1),
(39,'December 1, 1955',1),(39,'Montgomery Bus',1),
(40,'1979 to 1990',1),(40,'first woman',1),
(41,'35th',1),(41,'1961',1),(41,'Cuban Missile',1),
(42,'Mickey Mouse',1),(43,'The Tramp',1),
(45,'Belgian-born',1),(45,'Roman Holiday',1),(45,'1953',1),
(46,'Pop Art',1),(47,'Dutch Golden Age',1),
(48,'20-year',1),(48,'Los Angeles Lakers',1),(48,'five NBA',1),
(49,'Swedish',1),(49,'2018',1),(49,'Fridays for Future',1),
(53,'The Housekeeper and the Professor',1),
(54,'graphic novels',0),(54,'Violet Evergarden',0),
(56,'Shunsaku Kusanagi',0),
(58,'Neon Genesis Evangelion',1),
(59,'Perfect Blue',1),(59,'Tokyo Godfathers',1),(59,'Paprika',1),(59,'2010',1),
(60,'Studio Ghibli',1),(60,'Only Yesterday',1),(60,'1991',1),
(64,'In the Realm of the Senses',1),(64,'Merry Christmas',1),
(66,'former mayor of Osaka',1),
(68,'Minister of Justice',0),(68,'2016 to 2018',0),
(70,'To Live',1),(70,'Soul Mountain',0),(70,'The Republic of Whores',0),
(73,'poet, and translator',0),(74,'The Book of My Life',0),
(75,'Platform',1),(75,'The World',1),(77,'A City of Sadness',1),
(78,'A Brighter Summer Day',1),(78,'1987',0),(78,'Mahjong',1),(78,'1986',0),
(79,'car racer',1),(80,'Nothing to My Name',1),
(84,'City of Life and Death',1),(84,'2010',0),(84,'The King of Masks',0),
(85,'Dutch',1),(85,'shortest path',1),(86,'father of information theory',1),
(87,'rear admiral',1),(87,'COBOL',1),(88,'Lisp',1),
(89,'British-Canadian',1),(89,'backpropagation',1),
(90,'French-American',1),(90,'convolutional',1),(90,'New York University',1),
(91,'Stanford',1),(92,'OpenAI',1),(93,'Russian-born',1),
(94,'Research Scientist at OpenAI',0),
(95,'DeepMind',1),(95,'2014',1),(95,'AlphaGo',1),
(96,'Polish',1),(96,'1996',1),(97,'2018',1),(98,'French',1),(99,'Norwegian',1),
(112,'Hana Yori Dango',0),(112,'Nodame Cantabile',0),
(196,'Archbishop of Westminster',0),(196,'1989 to 2014',0),(196,'1994',0),
]
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
feats, ys, grp, tokp, miss = [], [], [], [], []
for i, anc, y in C:
    g, n, p, a = R[i]
    k = a.find(anc)
    if k < 0: miss.append((i, anc)); continue
    pre = a[:k].rstrip()
    ids = torch.cat([ids_for(n), tok(pre, add_special_tokens=False, return_tensors='pt')['input_ids'].to(model.device)], 1) if pre else ids_for(n)
    with torch.no_grad():
        out = model(ids, output_hidden_states=True)
    feats.append(torch.stack([h[0, -1].float().cpu() for h in out.hidden_states]).numpy())
    first = tok((' ' if pre and not pre.endswith('"') and not pre.endswith('(') else '') + anc, add_special_tokens=False)['input_ids'][0]
    tokp.append(torch.softmax(out.logits[0, -1].float(), -1)[first].item())
    ys.append(y); grp.append(i)
F = np.stack(feats); ys = np.array(ys); grp = np.array(grp); tokp = np.array(tokp)
print('漏掉的锚点:', miss)
print(f'细节总数 {len(ys)}，对的 {ys.sum()}，错的 {(ys==0).sum()}')
gkf = GroupKFold(n_splits=5)
AUC = {}
for L in range(1, F.shape[1]):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.05, class_weight='balanced'))
    pr = cross_val_predict(clf, F[:, L], ys, groups=grp, cv=gkf, method='predict_proba')[:, 1]
    AUC[L] = (roc_auc_score(ys, pr), pr)
for L in AUC: print(f'第 {L:2d} 层: AUC {AUC[L][0]:.2f}' + ('   <- 第28层' if L == 28 else ''))
best = max(AUC, key=lambda L: AUC[L][0])
print(f'最好的是第 {best} 层 AUC {AUC[best][0]:.2f}；第 28 层 AUC {AUC[28][0]:.2f}')
print(f'对照：模型自己说这个词的概率 AUC {roc_auc_score(ys, tokp):.2f}')
pr = AUC[28][1]
for th in (0.3, 0.5, 0.7):
    flag = pr < th
    print(f'门槛 {th}: 错的细节拦下 {(flag & (ys==0)).sum()}/{(ys==0).sum()}，对的细节误拦 {(flag & (ys==1)).sum()}/{(ys==1).sum()}')
print('===明细(第28层分数)===')
j = 0
for (i, anc, y) in C:
    if (i, anc) in miss: continue
    print(f'%{R[i][1]}|{anc}|{"对" if y else "错"}|{pr[j]:.2f}|{tokp[j]:.2f}'); j += 1
