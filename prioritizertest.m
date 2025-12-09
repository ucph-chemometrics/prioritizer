J = 17
X = dataset(rand(10,J));
target = dataset(rand(10,1));
variableprice=rand(10,1);
variablepriority=.3;
sampleprice = rand(J,1);
samplepriority=.1;
fewsamples = 1;
lambda = .001;

model = prioritizer_ver2(X,target,variableprice,variablepriority,sampleprice,samplepriority,lambda);
         
model.b'
shg