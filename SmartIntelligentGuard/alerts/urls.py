from django.urls import path
from . import views

urlpatterns = [
    path('', views.dashboard, name='dashboard'),
    path('api/alerts/', views.api_alerts, name='api_alerts'),
    path('clear-alerts/', views.clear_alerts, name='clear_alerts'),
    path('logout/', views.logout_view, name='logout'),
    path('screenshot/<path:file_path>', views.serve_screenshot, name='screenshot'),
]