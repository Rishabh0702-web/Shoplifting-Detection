from django.shortcuts import render, redirect
from django.http import FileResponse, Http404, JsonResponse
from django.utils import timezone
from django.db.models import Count, Avg
from .models import Alert
import os
import json
from django.conf import settings
from datetime import timedelta
from django.contrib.auth.decorators import login_required
from django.contrib.auth import logout as auth_logout

# Camera registry — should match CAMERAS in sig_main.py
CAMERA_LIST = [
    {"id": "cam1", "name": "Cam 1 — Main Entrance"},
    {"id": "cam2", "name": "Cam 2 — Store Floor"},
]


@login_required
def dashboard(request):
    now = timezone.now()
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    
    # Get selected camera from query param (default: all)
    selected_cam = request.GET.get('camera', 'all')
    
    # Base queryset
    base_qs = Alert.objects.all()
    today_qs = base_qs.filter(timestamp__gte=today_start)
    
    if selected_cam != 'all':
        filtered_qs = base_qs.filter(camera_id=selected_cam)
        filtered_today = today_qs.filter(camera_id=selected_cam)
    else:
        filtered_qs = base_qs
        filtered_today = today_qs
    
    alerts = filtered_qs[:50]
    total = filtered_qs.count()
    today_count = filtered_today.count()
    
    # Specific counts
    loiter_count = filtered_qs.filter(alert_type__icontains='Loitering').count()
    eating_count = filtered_qs.filter(alert_type__icontains='Eating').count()
    bag_count = filtered_qs.filter(alert_type__icontains='Bag').count()
    trial_count = filtered_qs.filter(alert_type__icontains='Trial').count()
    tag_count = filtered_qs.filter(alert_type__icontains='Tag').count()
    
    # Chart Data: Alert Types
    type_data = filtered_qs.values('alert_type').annotate(count=Count('id')).order_by('-count')
    type_counts = {item['alert_type']: item['count'] for item in type_data}
    
    # Chart Data: Hourly Distribution (Last 24 Hours)
    hourly_labels = []
    hourly_values = []
    for i in range(23, -1, -1):
        start_time = now - timedelta(hours=i)
        label = start_time.strftime("%H:00")
        count = filtered_qs.filter(
            timestamp__year=start_time.year,
            timestamp__month=start_time.month,
            timestamp__day=start_time.day,
            timestamp__hour=start_time.hour
        ).count()
        hourly_labels.append(label)
        hourly_values.append(count)

    # Last 7 days trend
    daily_labels = []
    daily_values = []
    for i in range(6, -1, -1):
        day = now - timedelta(days=i)
        day_start = day.replace(hour=0, minute=0, second=0, microsecond=0)
        day_end = day_start + timedelta(days=1)
        count = filtered_qs.filter(timestamp__gte=day_start, timestamp__lt=day_end).count()
        daily_labels.append(day.strftime("%a"))
        daily_values.append(count)

    # System uptime
    first_today = today_qs.order_by('timestamp').first()
    if first_today:
        uptime_delta = now - first_today.timestamp
        uptime_hours = int(uptime_delta.total_seconds() // 3600)
        uptime_mins = int((uptime_delta.total_seconds() % 3600) // 60)
        uptime_str = f"{uptime_hours}h {uptime_mins}m"
    else:
        uptime_str = "0h 0m"

    # Average confidence
    avg_conf = filtered_today.aggregate(avg=Avg('confidence'))['avg']
    avg_conf = round(avg_conf, 1) if avg_conf else 0

    # Cameras with their alert counts (for sidebar badges)
    camera_stats = []
    for cam in CAMERA_LIST:
        cam_count = today_qs.filter(camera_id=cam['id']).count()
        camera_stats.append({**cam, 'count': cam_count})

    # Feed image path for selected camera
    if selected_cam != 'all':
        feed_frame = f"screenshots/latest_frame_{selected_cam}.jpg"
    else:
        feed_frame = "screenshots/latest_frame.jpg"

    context = {
        'alerts': alerts,
        'total': total,
        'today_count': today_count,
        'loiter_count': loiter_count,
        'eating_count': eating_count,
        'bag_count': bag_count,
        'trial_count': trial_count,
        'tag_count': tag_count,
        'type_counts': type_counts,
        'hourly_labels': hourly_labels,
        'hourly_values': hourly_values,
        'daily_labels': daily_labels,
        'daily_values': daily_values,
        'uptime_str': uptime_str,
        'avg_conf': avg_conf,
        'username': request.user.username,
        'cameras': camera_stats,
        'selected_cam': selected_cam,
        'feed_frame': feed_frame,
    }
    return render(request, 'alerts/dashboard.html', context)


@login_required
def api_alerts(request):
    """JSON endpoint for real-time dashboard refresh."""
    now = timezone.now()
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    
    selected_cam = request.GET.get('camera', 'all')
    today_qs = Alert.objects.filter(timestamp__gte=today_start)
    
    if selected_cam != 'all':
        today_qs = today_qs.filter(camera_id=selected_cam)
    
    alerts = today_qs.order_by('-timestamp')[:20]
    
    data = {
        'today_count': today_qs.count(),
        'alerts': [
            {
                'id': a.id,
                'type': a.alert_type,
                'confidence': round(a.confidence, 1),
                'time': a.timestamp.strftime('%H:%M:%S'),
                'screenshot': a.screenshot,
                'camera_id': a.camera_id,
                'camera_name': a.camera_name,
            }
            for a in alerts
        ],
    }
    return JsonResponse(data)


@login_required
def clear_alerts(request):
    """Delete all alerts."""
    if request.method == 'POST':
        Alert.objects.all().delete()
    return redirect('dashboard')


def logout_view(request):
    auth_logout(request)
    return redirect('login')


def serve_screenshot(request, file_path):
    base_dir = os.path.join(settings.BASE_DIR, 'screenshots')
    full_path = os.path.join(settings.BASE_DIR, file_path)
    
    if os.path.exists(full_path) and full_path.startswith(str(settings.BASE_DIR)):
        return FileResponse(open(full_path, 'rb'), content_type="image/jpeg")
    raise Http404("Screenshot not found")