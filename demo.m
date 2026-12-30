clear
data = 'Obesity_base_clustering.mat';
load(data);
n = 20;
k = length(unique(y));
   
anchor_all = [k-1:1:k+3];            
beta_all   = [0.1,0.5,1,5,10,50];      
gamma_all  = [0.1,0.5,1,5,10,50]; 

mean_acc     = zeros(length(anchor_all), length(beta_all), length(gamma_all));
mean_nmi     = zeros(length(anchor_all), length(beta_all), length(gamma_all));
mean_ari     = zeros(length(anchor_all), length(beta_all), length(gamma_all));
mean_purity  = zeros(length(anchor_all), length(beta_all), length(gamma_all));
mean_entropy = zeros(length(anchor_all), length(beta_all), length(gamma_all));

std_acc      = zeros(length(anchor_all), length(beta_all), length(gamma_all));
std_nmi      = zeros(length(anchor_all), length(beta_all), length(gamma_all));
std_ari      = zeros(length(anchor_all), length(beta_all), length(gamma_all));
std_purity   = zeros(length(anchor_all), length(beta_all), length(gamma_all));
std_entropy  = zeros(length(anchor_all), length(beta_all), length(gamma_all));
    
    for ia = 1:length(anchor_all)   
    for beta_i = 1:length(beta_all)
    for gamma_i = 1:length(gamma_all)
        
        beta  = beta_all(beta_i);
        gamma = gamma_all(gamma_i);
        
        tic
        parfor i = 1:10
            
            [a, b] = size(E);
            zz = RandStream('mt19937ar','Seed',i);
            RandStream.setGlobalStream(zz);
            indx = randperm(b);
            EC_end = E(:, indx(1:n));
            M = Gbe(EC_end);
            [S_c, Z_c] = solve_ELATE(M', anchor_all(ia), beta, gamma);
            [U_c, ~, ~] = svd(S_c', 'econ');
            U_c_normalized = U_c ./ repmat(sqrt(sum(U_c.^2, 2)), 1, size(U_c, 2));
            [result] = myNMIACCwithmean(U_c_normalized, y, k);
            ACC(i)     = result(1);
            NMI(i)     = result(2);
            Purity(i)  = result(3);
            ARI(i)     = result(7);
            Entropy(i) = result(8);
        end
        toc
        
        mean_acc(ia, beta_i, gamma_i)     = mean(ACC);
        mean_nmi(ia, beta_i, gamma_i)     = mean(NMI);
        mean_ari(ia, beta_i, gamma_i)     = mean(ARI);
        mean_purity(ia, beta_i, gamma_i)  = mean(Purity);
        mean_entropy(ia, beta_i, gamma_i) = mean(Entropy);
        
        std_acc(ia, beta_i, gamma_i)      = std(ACC);
        std_nmi(ia, beta_i, gamma_i)      = std(NMI);
        std_ari(ia, beta_i, gamma_i)      = std(ARI);
        std_purity(ia, beta_i, gamma_i)   = std(Purity);
        std_entropy(ia, beta_i, gamma_i)  = std(Entropy);
    end
    end
    end
    
    [max_acc, idx_acc]         = max(mean_acc(:));
    [ia_acc, beta_acc, g_acc]  = ind2sub(size(mean_acc), idx_acc);
    std_acc_val                = std_acc(ia_acc, beta_acc, g_acc);

    [max_nmi, idx_nmi]         = max(mean_nmi(:));
    [ia_nmi, beta_nmi, g_nmi]  = ind2sub(size(mean_nmi), idx_nmi);
    std_nmi_val                = std_nmi(ia_nmi, beta_nmi, g_nmi);

    [max_ari, idx_ari]         = max(mean_ari(:));
    [ia_ari, beta_ari, g_ari]  = ind2sub(size(mean_ari), idx_ari);
    std_ari_val                = std_ari(ia_ari, beta_ari, g_ari);

    [max_purity, idx_purity]   = max(mean_purity(:));
    [ia_purity, beta_purity, g_pur] = ind2sub(size(mean_purity), idx_purity);
    std_purity_val             = std_purity(ia_purity, beta_purity, g_pur);

    [max_entropy, idx_entropy] = max(mean_entropy(:));
    [ia_entropy, beta_entropy, g_ent] = ind2sub(size(mean_entropy), idx_entropy);
    std_entropy_val            = std_entropy(ia_entropy, beta_entropy, g_ent);

    fprintf('\n================ ASGF Best Performance Report ================\n');
    fprintf('ACC     -> Max: %.4f | Std: %.4f (Anchor: %d, Beta: %.2f, Gamma: %.3f)\n', ...
        max_acc, std_acc_val, anchor_all(ia_acc), beta_all(beta_acc), gamma_all(g_acc));
    fprintf('ARI     -> Max: %.4f | Std: %.4f (Anchor: %d, Beta: %.2f, Gamma: %.3f)\n', ...
        max_ari, std_ari_val, anchor_all(ia_ari), beta_all(beta_ari), gamma_all(g_ari));
    fprintf('NMI     -> Max: %.4f | Std: %.4f (Anchor: %d, Beta: %.2f, Gamma: %.3f)\n', ...
        max_nmi, std_nmi_val, anchor_all(ia_nmi), beta_all(beta_nmi), gamma_all(g_nmi));
    fprintf('Purity  -> Max: %.4f | Std: %.4f (Anchor: %d, Beta: %.2f, Gamma: %.3f)\n', ...
        max_purity, std_purity_val, anchor_all(ia_purity), beta_all(beta_purity), gamma_all(g_pur));
    fprintf('Entropy -> Max: %.4f | Std: %.4f (Anchor: %d, Beta: %.2f, Gamma: %.3f)\n', ...
        max_entropy, std_entropy_val, anchor_all(ia_entropy), beta_all(beta_entropy), gamma_all(g_ent));
    fprintf('==============================================================\n');
