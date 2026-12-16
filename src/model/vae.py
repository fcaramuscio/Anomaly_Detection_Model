import torch
import torch.nn as nn


class VAE(nn.Module):

    #Limiti di sicurezza per evitare valori instabili di logvar.
    LOGVAR_MIN = -10.0
    LOGVAR_MAX = 10.0

    #definiamo il metodo costruttore
    def __init__(self, input_dim, latent_dim, dropout=0.1, n_hidden_layers=3):
        super(VAE, self).__init__()
        #Memorizzazione dei valori in input
        self.input_dim = input_dim
        self.latent_dim = latent_dim

        # =====================================================
        # DIMENSIONAMENTO AUTOMATICO DEI LAYER
        # =====================================================

        if latent_dim >= input_dim:
            #Applico dimensioni intermedie costanti quando non è possibile comprimere l'input.
            hidden_dims = [max(latent_dim + 1, 2)] * n_hidden_layers
        else:
            # Calcolo il rapporto di riduzione per ottenere un funnel progressivo.
            ratio = (latent_dim / input_dim) ** (1 / (n_hidden_layers + 1))
            # Genero automaticamente le dimensioni dei layer intermedi.
            hidden_dims = [
                round(input_dim * (ratio ** i))
                for i in range(1, n_hidden_layers + 1)
            ]
            # Evito dimensioni intermedie inferiori allo spazio latente.
            hidden_dims = [max(d, latent_dim + 1) for d in hidden_dims]
            # faccio in modo che si abbiamo la riduzione graduale dei valori
            for i in range(1, len(hidden_dims)):
                hidden_dims[i] = min(hidden_dims[i], hidden_dims[i - 1])

        dim1, dim2, dim3 = (hidden_dims + hidden_dims[-1:] * 3)[:3]

        # =====================================================
        # ENCODER
        # =====================================================

        self.encoder = nn.Sequential(

            nn.Linear(input_dim, dim1),
            nn.BatchNorm1d(dim1),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),

            nn.Linear(dim1, dim2),
            nn.BatchNorm1d(dim2),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),

            nn.Linear(dim2, dim3),
            nn.LeakyReLU(0.1)
        )

        # =====================================================
        # LATENT SPACE
        # =====================================================

        self.mu = nn.Linear(dim3, latent_dim)

        self.logvar = nn.Linear(dim3, latent_dim)

        # =====================================================
        # DECODER
        # =====================================================

        self.decoder = nn.Sequential(

            nn.Linear(latent_dim, dim3),
            nn.LeakyReLU(0.1),

            nn.Linear(dim3, dim2),
            nn.BatchNorm1d(dim2),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),

            nn.Linear(dim2, dim1),
            nn.BatchNorm1d(dim1),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),

            nn.Linear(dim1, input_dim),
            nn.Sigmoid()
        )

    # =====================================================
    # REPARAMETERIZATION
    # =====================================================

    def reparameterize(self, mu, logvar):
        #converto la log-varianza nella deviazione standerd
        std = torch.exp(0.5 * logvar)
        #genero rumore gaussiano con la stessa forma della deviazione standard
        epsilon = torch.randn_like(std)
        #costruisco il campione latente
        z = mu + epsilon * std

        return z

    # =====================================================
    # FORWARD
    # =====================================================

    def forward(self, x):

        encoded = self.encoder(x)

        mu = self.mu(encoded)

        logvar = self.logvar(encoded)


        logvar = torch.clamp(logvar, min=self.LOGVAR_MIN, max=self.LOGVAR_MAX)

        z = self.reparameterize(mu, logvar)

        reconstructed = self.decoder(z)

        return reconstructed, mu, logvar