

order=[
    {"id":1,"customer":"Alice","items":[{"name":"Laptop","price":800,"qty":1}],"status":"completed"},
{"id":2,"customer":"Bob","items":[{"name":"Phone","price":500,"qty":2}],"status":"pending"},
{"id":3,"customer":"Alice","items":[{"name":"Tablet","price":300,"qty":1},{"name":"Headphones","price":100,"qty":2}],"status":"completed"},
{"id":4,"customer":"Charlie","items":[{"name":"Laptop","price":800,"qty":1}],"status":"cancelled"},
{"id":5,"customer":"Bob","items":[{"name":"Tablet","price":300,"qty":3}],"status":"completed"},
]

clients={}
#  1. Garder uniquement les commandes terminées (status = 'completed').
# x=range(5)
# for q in x:
#    if order[q]["status"]=="completed":
#           print(order[q])
     
# 2. Calculer le montant total de chaque commande.
x=range(5)
for q in x:
   if order[q]["status"]=="completed":
          prix=order[q]["items"]
          for m in prix:
               x=m["price"]*m["qty"]
               print(f"le montant {q} total est :",x)

# 3. Calculer le total dépensé par chaque client et le nombre de commandes

# list=[]
# x=range(5)
# for q in x:
#    if order[q]["status"]=="completed":
#                             if order[q]["customer"]=="Alice":
#                                client1=order[q]["items"]
#                                tai=len(client1)
#                                x=range(tai)
#                                for m in client1:
#                                        x=m["price"]*m["qty"]
#                                        list.append(x)
# r_alice=list[0]+list[1]+list[2]
# print("le total depense par alice est :",r_alice)



# # le nombre de commande 
# list_c=[]
# x=range(5)
# for q in x:
#    if order[q]["status"]=="completed":
#        if order[q]["customer"]=="Alice":
#                                 client1=order[q]["items"]
#                                 tai=len(client1)
#                                 list_c.append(tai)
# print("la commande de alice contient :",list_c[0]+list_c[1],"commande")
                

# list=[]
# x=range(5)
# for q in x:
#    if order[q]["status"]=="completed":
#                             if order[q]["customer"]=="Bob":
#                                client1=order[q]["items"]
#                                tai=len(client1)
                               
#                                x=range(tai)
#                                for m in client1:
#                                        x=m["price"]*m["qty"]
#                                        list.append(x)
#                                        r_bob=list[0]
# print("le total depense par Bob est :",r_bob)      

# le nombre de commande 
# list_c=[]
# x=range(5)
# for q in x:
#    if order[q]["status"]=="completed":
#        if order[q]["customer"]=="Bob":
#                                 client1=order[q]["items"]
#                                 tai=len(client1)
#                                 list_c.append(tai)
# print("la commande de Bob contient :",list_c[0],"commande")
                  

                              
                                      
                                      
# 4. Trouver le client qui a dépensé le plus et la moyenne des commandes.
# n=print(r_bob>r_alice)

# if n==True:
#        print("celui qui a le plus depense est :Bob")
# else: print("celui qui a le plus depense est :Alice")
                

#  calcule de la moyenne 
# s=(r_alice)/2
# print("la moyenne de alice est de :",s)

# s=(r_bob)/1
# print("la moyenne de bob est de :",s)
# transformons le resultat en liste
                              
# 5. Transformer le résultat en liste triée du plus gros au plus petit client.                        

# liste=sorted({"Alice":"1300","Bob":"900"})

# print("la liste est :",liste)                                     
                                     
                                    #  exercice 2
logs = [
{"user": "Alice", "action": "login", "duration": 5},
{"user": "Bob", "action": "login", "duration": 3},
{"user": "Alice", "action": "view", "duration": 15},
{"user": "Alice", "action": "logout", "duration": 2},
{"user": "Bob", "action": "view", "duration": 20},
{"user": "Bob", "action": "logout", "duration": 1},
{"user": "Charlie", "action": "login", "duration": 4},
{"user": "Charlie", "action": "view", "duration": 10}
]

# 1. Calculer le temps total passé par chaque utilisateur
# taille=len(logs)
# tail=range(taille)
# table=[]
# for t in tail:
#     #  print(logs[t])
#      g=len(logs[t])
#      h=logs[t]["user"]
#      if h=="Alice":
#           c=logs[t]["duration"]

#           table.append(c)
# o=len(table)
# print(o)

# if o==3:
#     total_alice = table[1]+table[2]+table[0]
#     print("le de Alice tatal est :",total_alice)
          

# taille=len(logs)
# tail=range(taille)
# table=[]
# for t in tail:
#     #  print(logs[t])
#      g=len(logs[t])
#      h=logs[t]["user"]
#      if h=="Bob":
#           c=logs[t]["duration"]

#           table.append(c)
# o=len(table)
# print(o)

# if o==3:
#     total_bob = table[1]+table[2]+table[0]
#     print("le de Bob tatal est :",total_bob)


# taille=len(logs)
# tail=range(taille)
# table=[]
# for t in tail:
#     #  print(logs[t])
#      g=len(logs[t])
#      h=logs[t]["user"]
#      if h=="Charlie":
#           c=logs[t]["duration"]

#           table.append(c)
# o=len(table)
# print(o)

# if o==3:
#     total_charlie = table[1]+table[2]
#     print("le de Charlie tatal est :",total_charlie)


# comptons le nombre d action effectue par l utilisateur


# taille=len(logs)
# tail=range(taille)
# table=[]
# for t in tail:
#     #  print(logs[t])
#      g=len(logs[t])
#      h=logs[t]["user"]
#      if h=="Charlie":
#           c=logs[t]["action"]
#           table.append(c)
# t_charlie=len(table)
# print("le nombre d action de Charlie est  :",t_charlie)

# taille=len(logs)
# tail=range(taille)
# table=[]
# for t in tail:
#     #  print(logs[t])
#      g=len(logs[t])
#      h=logs[t]["user"]
#      if h=="Alice":
#           c=logs[t]["action"]
#           table.append(c)
# t_alice=len(table)
# print("le nombre d action de Alice est  :",t_alice)

# taille=len(logs)
# tail=range(taille)
# table=[]
# for t in tail:
#     #  print(logs[t])
#      g=len(logs[t])
#      h=logs[t]["user"]
#      if h=="Bob":
#           c=logs[t]["action"]
#           table.append(c)
# t_bob=len(table)
# print("le nombre d action de Bob est  :",t_bob)

# # trouvons l utilisateur le plus actif

# if t_bob>t_charlie:
#      if t_bob>t_alice:
#           print("le plus actif est :Bob")
#      else:print("le plus actif est :Alice")
# else:
#      if t_charlie>t_alice:
#           print("le plus actif est :Charlie")
#      else:print("le plus actif est :Alice")

# # Calculer la durée moyenne des sessions
# moyenne_alice=total_alice/o_alice
# print("la moyenne de alice est :",moyenne_alice)

# moyenne_bob=total_bob/o_bob
# print("la moyenne de alice est :",moyenne_alice)

# moyenne_charlie=total_charlie/o_charlie
# print("la moyenne de alice est :",moyenne_alice)

# Créer une liste triée des utilisateurs par temps passé

# liste=sorted({"alice":"22","Bob":"24","Charlie":"14"})

# print("la liste est :",liste)