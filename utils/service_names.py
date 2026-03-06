TT_BUSINESS_SERVICES = [
    "ts-admin-basic-info-service",
    "ts-admin-order-service",
    "ts-admin-route-service",
    "ts-admin-travel-service",
    "ts-admin-user-service",
    "ts-assurance-service",
    "ts-auth-service",
    "ts-avatar-service",
    "ts-basic-service",
    "ts-cancel-service",
    "ts-config-service",
    "ts-consign-service",
    "ts-consign-price-service",
    "ts-contacts-service",
    "ts-execute-service",
    "ts-food-map-service",
    "ts-food-service",
    "ts-inside-payment-service",
    "ts-news-service",
    "ts-notification-service",
    "ts-order-service",
    "ts-order-other-service",
    "ts-payment-service",
    "ts-preserve-service",
    "ts-preserve-other-service",
    "ts-price-service",
    "ts-rebook-service",
    "ts-route-service",
    "ts-route-plan-service",
    "ts-seat-service",
    "ts-security-service",
    "ts-station-service",
    "ts-ticket-office-service",
    "ts-ticketinfo-service",
    "ts-train-service",
    "ts-travel-service",
    "ts-travel-plan-service",
    "ts-travel2-service",
    "ts-ui-dashboard",
    "ts-user-service",
    "ts-verification-code-service",
    "ts-voucher-service",
]

TT_STATEFUL_COMPONENTS = [
    # MongoDB
    "ts-assurance-mongo",
    "ts-auth-mongo",
    "ts-config-mongo",
    "ts-consign-mongo",
    "ts-consign-price-mongo",
    "ts-contacts-mongo",
    "ts-food-map-mongo",
    "ts-food-mongo",
    "ts-inside-payment-mongo",
    "ts-notification-mongo",
    "ts-order-mongo",
    "ts-order-other-mongo",
    "ts-payment-mongo",
    "ts-preserve-mongo",
    "ts-preserve-other-mongo",
    "ts-price-mongo",
    "ts-route-mongo",
    "ts-security-mongo",
    "ts-station-mongo",
    "ts-ticket-office-mongo",
    "ts-train-mongo",
    "ts-travel-mongo",
    "ts-travel2-mongo",
    "ts-user-mongo",

    # MySQL
    "ts-food-mysql",
    "ts-voucher-mysql",
]
TT_K8S_INFRA = [
    "ts_container-network",   # global container network metrics
    "ip-",                     # node metrics (prefix match)
]
SS_BUSINESS_SERVICES = [
    "carts",
    "catalogue",
    "front-end",
    "orders",
    "payment",
    "queue-master",
    "shipping",
    "user",
    "session",

]
SS_STATEFUL_COMPONENTS = [
    "carts-db",
    "catalogue-db",
    "orders-db",
    "session-db",
    "user-db",
    "rabbitmq",
]
SS_K8S_INFRA = [
    "rabbitmq-exporter",
    "loadgenerator",
    "queue",
    "ip-",   # node metrics
]
OB_BUSINESS_SERVICES = [
    "adservice",
    "cartservice",
    "checkoutservice",
    "currencyservice",
    "emailservice",
    "frontend",
    "frontend-external",
    "paymentservice",
    "productcatalogservice",
    "recommendationservice",
    "shippingservice",
]
OB_STATEFUL_COMPONENTS = [
    "redis",
]
OB_K8S_INFRA = [
    "loadgenerator",
    "ip-",   # node metrics
]
